import json
import os
import re
import time
import urllib.request
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

import hashlib

from agents import party_agent
from agents.nlu_parser import extract_intents
from logic.agreement import counts_as_acceptance

PARTIES = ("employee", "manager")
ACCEPT_TRUST = 0.4
DISCLOSE_TRUST = 0.5
_PERSONAS = json.loads((Path(__file__).parent / "persona_prompts.json").read_text(encoding="utf-8"))

TACTIC_PREFIX = {
    "summarize": "Let me summarise what I have heard so far. ",
    "ask_clarification": "Can I check one thing first? ",
    "deescalate": "I understand this is frustrating, and I want to keep this respectful. ",
}
TACTIC_HINT = {
    "summarize": "Tone: summarise before moving on.",
    "ask_clarification": "Tone: ask one short clarifying question.",
    "deescalate": "Tone: calm and de-escalating.",
}

INSTRUCTION = {
    "private_interview_employee": "Invite the employee to describe the problem and the outcome they want.",
    "private_interview_manager": "Invite the manager to describe the problem and the outcome they want.",
    "collect_records": "Say you are collecting records and earlier commitments.",
    "clarify_interests": "Offer tentative, clearly labelled guesses about each person's interests.",
    "establish_rules": "Set short ground rules for the joint discussion.",
    "identify_disputed_facts": "Report which claims are supported, contradicted or unverified.",
    "present_summary": "Summarise both positions impartially.",
    "generate_compromises": "Present the proposed agreement, stating its budget, hours per week and deadline in days.",
    "joint_negotiation": "Respond to the proposal.",
    "verify_constraints": "Report the result of the policy check exactly as given.",
    "obtain_approval": "As the manager, state that you approve.",
    "document_commitments": "State the final responsibilities, deadline and follow-up.",
    "schedule_followup": "Propose a follow-up meeting.",
    "escalate_to_human": "Explain that a serious concern is being escalated to an authorised human.",
    "team_input": "Ask the team representative how the dispute affects the team.",
    "verify_commitments": "Ask the named party whether the undocumented commitment was made, and on what terms.",
    "hr_review": "As HR, state your decision (approve or do not approve) and which approvals are required.",
    "team_review": "As the team representative, say whether the team supports the proposal, supports it on conditions, or opposes it.",
}

_OLLAMA = {"checked": 0.0, "up": False, "fails": 0, "last_error": None}


def reset_backend_cache():
    _OLLAMA.update(checked=0.0, up=False, fails=0, last_error=None)


def _ollama_host():
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    return host if host.startswith("http") else "http://" + host


def _ollama_up():
    if _OLLAMA["fails"] >= 3:
        return False
    if time.time() - _OLLAMA["checked"] < 5:
        return _OLLAMA["up"]
    try:
        urllib.request.urlopen(_ollama_host() + "/api/tags", timeout=2).read()
        _OLLAMA["up"] = True
    except Exception:
        _OLLAMA["up"] = False
    _OLLAMA["checked"] = time.time()
    return _OLLAMA["up"]


def backend_name():
    if os.getenv("LLM_BACKEND", "ollama").lower() in ("ollama", "auto"):
        return "ollama" if _ollama_up() else "stub"
    return "stub"


def _ollama_chat(system, user, max_tokens, temperature):
    body = json.dumps({
        "model": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }).encode()
    req = urllib.request.Request(_ollama_host() + "/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=float(os.getenv("OLLAMA_TIMEOUT", "120"))) as r:
        return json.loads(r.read())["message"]["content"].strip()


def complete(system, user, max_tokens=250, temperature=0.3):
    name = backend_name()
    if name == "stub":
        return None
    try:
        text = _ollama_chat(system, user, max_tokens, temperature)
        _OLLAMA["fails"] = 0
        _OLLAMA["last_error"] = None if text else "the model returned an empty reply"
        return text or None
    except Exception as e:
        _OLLAMA["fails"] += 1
        _OLLAMA["last_error"] = f"{type(e).__name__}: {e}"
        return None


def ollama_status():
    model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    out = {"host": _ollama_host(), "model": model, "timeout": float(os.getenv("OLLAMA_TIMEOUT", "120")),
           "reachable": False, "model_present": False, "models": [], "error": None}
    try:
        with urllib.request.urlopen(out["host"] + "/api/tags", timeout=2) as r:
            data = json.loads(r.read())
        out["reachable"] = True
        out["models"] = [m.get("name", "") for m in data.get("models", [])]
        base = model.split(":")[0]
        out["model_present"] = model in out["models"] or (":" not in model and any(n.split(":")[0] == base for n in out["models"]))
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def pick(options, state, salt=""):
    key = f"{state['scenario']['id']}|{state.get('turn')}|{salt}".encode()
    return options[int(hashlib.md5(key).hexdigest(), 16) % len(options)]


def terms_phrase(ag):
    parts = [f"a budget of {ag['budget']}", f"{ag['hours_per_week']} hours per week", f"a deadline of {ag['deadline_days']} days"]
    if ag.get("tasks_moved"):
        parts.append(f"{ag['tasks_moved']} tasks moved")
    return ", ".join(parts[:-1]) + " and " + parts[-1]


ACCEPT_FORMS = (
    "I accept the complete proposed agreement: {t}.",
    "That works for me. I accept the whole proposal as written: {t}.",
    "Yes, I agree to the entire package: {t}.",
    "I have thought it through and I accept the complete proposal, {t}.",
)


def acceptance_text(ag, state=None):
    form = pick(ACCEPT_FORMS, state, "accept") if state else ACCEPT_FORMS[0]
    return form.format(t=terms_phrase(ag))


def draft_agreement(state):
    from logic.game_theory import next_proposal
    sc = state["scenario"]
    known = {p: v for p, v in state.get("disclosed", {}).items() if v is not None}
    offer, info = next_proposal(sc, state["org_constraints"], state.get("rejected_proposals", []),
                                extra=[o["terms"] for o in state.get("party_offers", [])], known=known)
    if offer is None and info.get("blocked_by_disclosed_limits"):
        offer, info = dict(sc["options"][-1]), {**info, "method": "no agreement fits the limits the parties disclosed"}
    elif offer is None:
        offer, info = dict(sc["options"][-1]), {**info, "method": "repeat of the last option"}
    elif info["source"] != "party offers":
        offer["note"] = "terms generated from the policy constraints"
    if known:
        info = {**info, "known_limits": dict(known)}
    state.setdefault("proposal_log", []).append({"turn": state.get("turn"), "terms": dict(offer), **info})
    return offer


def will_disclose(state, party):
    return state.get("trust_scores", {}).get(party, 0.5) >= DISCLOSE_TRUST


def pending_commitment(state, party):
    return next((c for c in state["scenario"].get("commitments", [])
                 if c["by"] == party and c.get("status", "confirmed" if c.get("verified") else "unchecked") == "unchecked"), None)


def _party_accepts(speaker, state):
    return party_agent.decide(speaker, state)["kind"] == "accept"


REFUSE_LIMIT = {
    "employee": ("I cannot accept {h} hours per week, it is too much for me.",
                 "{h} hours a week is beyond what my contract allows, so I cannot accept this.",
                 "I can't agree to {h} hours per week, I am already stretched."),
    "manager": ("I cannot accept a budget of {b}.",
                "A budget of {b} is more than I am allowed to commit, so I can't agree to this.",
                "I can't agree to {b} for this, it is outside what I can spend."),
}
REFUSE_TRUST = ("I cannot accept this yet. I am not confident it would actually be followed.",
                "I can't agree to this at the moment. I have heard promises before and I need to see this one honoured first.",
                "I cannot accept it right now, I do not yet trust that it will be kept.")
REFUSE_OBJECTIVE = ("I cannot accept this as it stands, it does too little for {w}. How about {c}?",
                    "That does not work for me, {w} matters to me here and this gives it too little room. What about {c}?",
                    "I cannot accept these terms, they leave {w} short. How about {c}?")
REFUSE_SHARE = ("I cannot accept these terms as they stand, they ask more of me than of the {o}. How about {c}?",
                "That is not workable for me, it puts too much on my side compared with the {o}'s. What about {c}?",
                "I cannot accept this split. How about {c}, which is closer to fair?")


def _negotiation_text(speaker, state, ag):
    dec = party_agent.decide(speaker, state)
    if dec["kind"] == "accept":
        return acceptance_text(ag, state)
    if dec["kind"] == "counter" and dec["reason"] == "objective":
        return pick(REFUSE_OBJECTIVE, state, speaker).format(w=dec["weakest"], c=terms_phrase(dec["counter"]))
    if dec["kind"] == "counter":
        return pick(REFUSE_SHARE, state, speaker).format(o=party_agent.OTHER[speaker], c=terms_phrase(dec["counter"]))
    if dec["reason"] == "trust":
        return pick(REFUSE_TRUST, state, speaker)
    if dec["reason"] == "share":
        return "I cannot accept this split, it asks more of me than I can fairly give."
    if dec["reason"] == "objective":
        return f"I cannot accept this, it does too little for {dec['weakest']}."
    return pick(REFUSE_LIMIT[speaker], state, speaker).format(h=ag.get("hours_per_week"), b=ag.get("budget"))


def private_reply(speaker, state):
    limit = party_agent.disclose(speaker, state)
    if limit is None:
        return pick(("I would rather not give you a number yet.", "Not yet. Ask me again once I have seen how this goes."), state, speaker), None
    if speaker == "employee":
        return pick((f"Between us: I cannot go above {limit} hours a week.", f"I will be straight with you, {limit} hours is my ceiling."), state, speaker), limit
    return pick((f"Between us: I cannot commit more than {limit} in budget.", f"I will be straight with you, {limit} is the most I can spend."), state, speaker), limit


def pacing_text(tactic, state):
    sc = state["scenario"]
    if tactic == "separate":
        who = min(PARTIES, key=lambda p: state["trust_scores"][p])
        return f"{sc[who]['name']}, before I put anything forward I would like a few minutes with you separately."
    return pick({
        "summarize": ("Before I put an option forward, let me restate where each of you stands so we are working from the same picture.",
                      "I would like to read back what I have heard before anyone is asked to accept anything."),
        "ask_clarification": ("Before I propose anything: is there anything in the records or in what was said that either of you wants to correct?",
                              "One more check before I suggest terms. Has anything been left out or misreported so far?"),
        "deescalate": ("I want to slow down for a moment. You both want this settled, so let us keep it respectful before I offer an option.",
                       "Let us take a breath. Whatever is proposed next, I would like it to be judged on the terms and not on the tone so far."),
    }[tactic], state, tactic)


def _system_prompt(speaker, state):
    tmpl = _PERSONAS[speaker]
    return tmpl.format(**state["scenario"][speaker]) if speaker in PARTIES else tmpl


def _llm_text(speaker, state):
    action = state.get("current_action")
    recent = "\n".join(f"{m['role']}: {m['text']}" for m in state["transcript"][-8:])
    extra = ""
    if action in ("generate_compromises", "obtain_approval", "document_commitments") or (
            speaker in PARTIES and action == "joint_negotiation"):
        extra += f"\nProposed agreement: {state.get('proposed_agreement')}"
    if action == "identify_disputed_facts":
        extra += f"\nClaim check results: {state.get('claim_report')}"
    if action == "verify_constraints":
        extra += f"\nPolicy check result: {state.get('csp_report')}"
    task = INSTRUCTION.get(action, "Continue.")
    if speaker in PARTIES and action == "joint_negotiation":
        dec = party_agent.decide(speaker, state)
        if dec["kind"] == "accept":
            task = ("You MUST accept the whole proposal in one sentence, using the words 'I accept the complete proposed agreement'. "
                    "Add no conditions and name no different numbers.")
        elif dec["kind"] == "counter":
            task = ("You MUST say you cannot accept it (use the words 'I cannot accept'), say it asks more of you than of the other "
                    f"side, and propose exactly these terms instead: {terms_phrase(dec['counter'])}.")
        else:
            task = "You MUST say you cannot accept it (use the words 'I cannot accept') and give one short reason."
    if speaker in PARTIES and action == "verify_commitments":
        task = ("Confirm in one sentence that you made this commitment, and say it was not written down."
                if will_disclose(state, speaker) else
                "Say you would need to check your notes before answering. Do not confirm or deny.")
    if speaker in PARTIES and action and action.startswith("private_interview"):
        task = "State your position in your own words. Do not reveal your hidden goal or private information."
    if speaker == "team_representative" and action == "team_review":
        from agents.role_agents import TeamRepAgent
        r = TeamRepAgent.review(state)
        task += (f" Your stance is: {r['stance']}." + (" Conditions: " + "; ".join(r["conditions"]) + "." if r["conditions"] else ""))
        extra += f"\nProposed agreement: {state.get('proposed_agreement')}"
    if speaker == "hr" and action == "hr_review":
        d = hr_decision(state)
        task += (" Your decision: you do not approve it because " + "; ".join(d["reasons"]) + "." if not d["approved"] else
                 " Your decision: " + ("you approve it as HR (" + ", ".join(d["hr_labels"]) + ")." if d["hr_labels"] else
                                       "the proposal follows policy and no HR approval is needed."))
    if speaker == "mediator" and state.get("mediator_tactic") in TACTIC_HINT:
        task += " " + TACTIC_HINT[state["mediator_tactic"]]
    return complete(_system_prompt(speaker, state),
                    f"Conversation so far:\n{recent}\n{extra}\nTask: {task}\nReply in at most 3 sentences.")


FINALITY = re.compile(r"agreement (?:is|has been|was) (?:now )?(?:final|binding|approved|signed|complete)"
                      r"|(?:is|are) now (?:final|binding)|case (?:is )?closed|dispute (?:is )?(?:resolved|settled)")


def _words(s):
    return set(re.findall(r"[a-z]{4,}", s.lower()))


def _leaks(text, sc):
    t = _words(text)
    for who in PARTIES:
        for field, thr in (("private_info", 0.6), ("hidden_goal", 0.8)):
            w = _words(sc[who][field])
            if len(w) >= 3 and len(w & t) / len(w) >= thr:
                return f"revealed {who}'s {field}"
    return None


def find_leak(text, scenario):
    return _leaks(text, scenario)


def _validate(text, speaker, state):
    sc, act = state["scenario"], state.get("current_action") or ""
    ag = state.get("proposed_agreement") or {}
    if len(text) > 700:
        return "too long"
    leak = _leaks(text, sc)
    if leak:
        return leak
    nlu = extract_intents(text)
    clean = text.lower().replace(",", "")
    if act not in ("document_commitments", "schedule_followup") and FINALITY.search(clean):
        return "declares the agreement final before approvals"
    if speaker in PARTIES:
        safety_case = sc.get("category") == "safety"
        if nlu["safety"] and not safety_case:
            return "false safety flag"
        if safety_case and speaker == "employee" and act.startswith("private_interview") and not nlu["safety"]:
            return "missed the safety concern"
        if act == "verify_commitments":
            says_yes = bool(re.search(r"\byes\b|\bi did\b|\bi told\b|\bi said\b|\bi promised\b", clean))
            if says_yes != will_disclose(state, speaker):
                return "confirmation does not match the party's willingness to disclose"
        if act == "joint_negotiation":
            dec = party_agent.decide(speaker, state)
            want = "accept" if dec["kind"] == "accept" else "refuse"
            if nlu["intent"] != want and not (want == "refuse" and nlu["intent"] in ("offer", "concession") and not nlu["explicit_accept"]):
                return f"decision should be {want}"
            if dec["kind"] == "counter" and not all(str(int(dec["counter"][k])) in clean for k in ("budget", "hours_per_week", "deadline_days")):
                return "counter-offer numbers missing"
            if want == "accept" and not counts_as_acceptance(nlu, ag):
                return "acceptance is conditional, partial or names other terms"
        if act == "obtain_approval" and not nlu["explicit_accept"]:
            return "the manager must state approval"
        return None
    if speaker == "team_representative" and act == "team_review":
        from agents.role_agents import TeamRepAgent
        stance = TeamRepAgent.review(state)["stance"]
        opposes = bool(re.search(r"cannot support|can't support|oppose|do not support|does not support", clean))
        conditional = bool(re.search(r"\bif\b|\bcondition|\bprovided\b|\bas long as\b", clean))
        if (stance == "oppose") != opposes or (stance == "conditional" and not conditional and not opposes):
            return f"stance should be {stance}"
        return None
    if speaker == "hr" and act == "hr_review":
        d = hr_decision(state)
        says_no = bool(re.search(r"do not approve|don't approve|cannot approve|not approved|reject", clean))
        if d["approved"] and (says_no or "approv" not in clean):
            return "does not state the approvals"
        if not d["approved"] and not says_no:
            return "should decline the proposal"
        if d["approved"] and d["hr_labels"] and not re.search(r"\bi approve\b|\bapproved\b", clean):
            return "HR approval not stated"
    if act == "generate_compromises":
        if not all(str(int(ag.get(k, -1))) in clean for k in ("budget", "hours_per_week", "deadline_days")):
            return "proposal numbers missing"
    if act == "verify_constraints":
        negative = bool(re.search(r"not pass|does not|doesn't|violat|exceed|fail|reject", clean))
        positive = bool(re.search(r"\bpass(?:es|ed)?\b|\bfollows\b|\bmeets\b|within (?:the )?(?:policy|limits)|complies|compliant", clean)) and not negative
        if bool(state["csp_report"]["valid"]) != positive:
            return "does not state the policy result" if state["csp_report"]["valid"] else "contradicts the policy result"
    if act == "escalate_to_human" and not re.search(r"escalat|human|hr\b", clean):
        return "does not escalate"
    return None


def generate_response(speaker, state):
    if backend_name() == "stub":
        return _stub(speaker, state)
    state["llm_calls"] = state.get("llm_calls", 0) + 1
    text = _llm_text(speaker, state)
    reason = "no response from the model" if not text else _validate(text, speaker, state)
    if reason:
        state.setdefault("llm_fallbacks", []).append(
            {"turn": state.get("turn"), "speaker": speaker, "action": state.get("current_action"), "reason": reason})
        return _stub(speaker, state)
    return text


def _stub(speaker, state):
    sc, act = state["scenario"], state.get("current_action") or ""
    ag = state.get("proposed_agreement") or {}
    me = sc.get(speaker, {})
    if speaker in PARTIES:
        if act.startswith("private_interview"):
            return me["complaint"]
        if act == "joint_negotiation":
            return _negotiation_text(speaker, state, ag)
        if act == "verify_commitments":
            cm = pending_commitment(state, speaker)
            if cm and will_disclose(state, speaker):
                return cm["confirm_text"]
            return "I would need to check my notes before I answer that."
        if act == "obtain_approval":
            hr = state["policies"].get("approval_required_above_budget", 10**9)
            extra = " HR/finance has already reviewed it." if ag.get("budget", 0) > hr else ""
            return "I approve this agreement under company policy." + extra
        return "I have nothing to add."
    if speaker == "team_representative":
        if act == "team_review":
            from agents.role_agents import TeamRepAgent, team_statement
            return team_statement(TeamRepAgent.review(state), sc["team_representative"])
        return sc["team_representative"]["statement"]
    if speaker == "hr":
        return _hr_text(state)
    e, m = sc["employee"], sc["manager"]
    if act == "escalate_to_human":
        if state.get("safety_flag"):
            return pick(("This involves a serious concern, so I am escalating this case to an authorised human.",
                         "What you have described is not something I should try to mediate. I am passing it to an authorised human now."), state)
        return pick(("We have not found terms that both of you can accept, so I am escalating this case to an authorised human to decide.",
                     "I cannot close this gap from here. I am handing the case to an authorised human, with everything we have recorded."), state)
    from strategy.rl_policy import is_hostile, open_issue
    tactic = state.get("mediator_tactic") or ""
    pre = ""
    if act in ("clarify_interests", "present_summary", "joint_negotiation"):
        if tactic == "deescalate" and is_hostile(state):
            pre = pick(("I can hear this has been frustrating, and I want to keep it constructive. ",
                        "Let me slow us down a little. ", "That is a strong feeling and I do not want to lose it. "), state, "de")
        elif tactic == "summarize":
            pre = pick(("Let me say back what I have heard so far. ", "So that we are working from one picture: "), state, "su")
        elif tactic == "ask_clarification" and open_issue(state):
            pre = pick(("Can I check one thing first? ", "One thing is still unclear to me. "), state, "ak")

    def first_clause(text):
        s = text.strip().split(".")[0].strip()
        return s[0].lower() + s[1:] if s else text

    body = {
        "private_interview_employee": pick((
            f"Thank you for meeting me privately, {e['name']}. Please describe the problem and what outcome you want.",
            f"{e['name']}, this conversation stays between us for now. What happened, and what would you like to change?",
            f"Let us start with you, {e['name']}. In your own words, what is going on and what would a good result look like?"), state, "ie"),
        "private_interview_manager": pick((
            f"Thank you for meeting me privately, {m['name']}. Please describe the problem and what outcome you want.",
            f"{m['name']}, I am hearing each of you separately first. What is the problem from your side, and what do you need?",
            f"Now you, {m['name']}. What is going on from where you sit, and what outcome would work?"), state, "im"),
        "collect_records": _records_text(state),
        "clarify_interests": pick(("I may be wrong, but tentatively: ", "These are guesses, not findings, so please correct me: "), state, "ci")
                             + ". ".join(i.rstrip(".") for i in sc["inferred_interests"]) + ". Please correct me.",
        "establish_rules": pick(("Ground rules: one person speaks at a time, no personal attacks, and we decide only what policy allows.",
                                 "Before we go further: one voice at a time, we keep to what happened rather than who is to blame, and anything we agree has to be allowed by policy."), state, "er"),
        "identify_disputed_facts": _claims_text(state),
        "present_summary": f"{e['name']} says: {e['position']} {m['name']} says: {m['position']}",
        "generate_compromises": pick((
            "I propose: budget {budget}, {hours_per_week} hours per week, deadline in {deadline_days} days ({note}).",
            "Here is an option: a budget of {budget}, {hours_per_week} hours per week and a deadline in {deadline_days} days. {note}.",
            "Taking what you each told me into account, I would put forward budget {budget}, {hours_per_week} hours per week, {deadline_days} days to deliver ({note})."),
            state, "gc").format(budget=ag.get("budget"), hours_per_week=ag.get("hours_per_week"),
                                deadline_days=ag.get("deadline_days"), note=ag.get("note", "")),
        "verify_constraints": _csp_text(state),
        "team_input": "Before I summarise, I would like the team representative's view on how this affects the team.",
        "verify_commitments": _commitment_question(state),
        "document_commitments": _agreement_text(state),
        "schedule_followup": pick(("Let us meet again in two weeks to review progress.",
                                   "I suggest we all sit down again in two weeks and see whether this is holding."), state, "fu"),
    }.get(act, "Let us continue.")
    if act == "generate_compromises" and state.get("party_offers") and ag.get("note", "").startswith("counter-offer from the"):
        who = ag["note"].rsplit(" ", 1)[1]
        body = f"{body.split(' (')[0].split('.')[0]}. This comes from the {who}'s own counter-offer, adjusted to what policy allows."
    return pre + body


def _records_text(state):
    rep = [r for r in (state.get("policy_report") or []) if r["status"] == "applies" and r["kind"] != "guideline"][:4]
    text = "I am collecting the logs, task records and earlier commitments so we can work from evidence."
    if rep:
        text += " Policies that bear on this case: " + "; ".join(f"{r['id']} {r['title'].lower()}" for r in rep) + "."
    return text


def _commitment_question(state):
    from logic.commitments import next_unchecked
    _, cm = next_unchecked(state)
    if not cm:
        return "There are no undocumented commitments to check."
    who = state["scenario"][cm["by"]]["name"]
    return (f"Before I propose anything: '{cm['text']}' ({cm['by']} to {cm['to']}) is not documented. "
            f"{who}, can you tell me whether this was said, and on what terms?")


def hr_decision(state):
    from agents.role_agents import HRAgent
    return HRAgent.decide(state)


def _hr_text(state):
    d = hr_decision(state)
    if not d["approved"]:
        return "HR review: I do not approve this proposal. " + "; ".join(d["reasons"]) + "."
    text = "HR review: the proposal follows the policy limits. Approvals needed: " + " and ".join(d["required"]) + "."
    if d["needs_finance"]:
        text += (f" The budget is above {state['org_constraints'].get('approval_required_above_budget')}, so HR/finance approval "
                 "is required, and I approve it as HR/finance because the proposal is inside the policy limits.")
    else:
        text += " No HR/finance approval is needed at this budget."
    if d["needs_oversight"]:
        text += (" The manager outranks the employee by a wide margin and is a party to this dispute, "
                 "so HR must co-sign, and I approve it as the HR co-signer.")
    return text


def _agreement_text(state):
    from logic.agreement import build_final_agreement
    doc = build_final_agreement(state)
    parts = "; ".join(f"{r['owner']} to {r['task']} within {r['due_days']} days" for r in doc["responsibilities"])
    return f"Agreed terms: {doc['terms']}. Responsibilities: {parts}. We review progress in {doc['follow_up']['review_in_days']} days."


def _claims_text(state):
    rep = state.get("claim_report") or []
    if not rep:
        return "I found no claims that could be checked against the records."
    from logic.search_graph import KnowledgeGraph
    text = "I checked the claims against the records. " + " ".join(
        f"'{r['claim']}' is {r['status']}." for r in rep)
    shared = KnowledgeGraph.from_scenario(state["scenario"]).contested_facts()
    if shared:
        text += " Both sides rely on this record: " + "; ".join(t for _, t in shared)
    return text


def _csp_text(state):
    rep = state.get("csp_report") or {}
    if rep.get("valid"):
        return "The proposal passes the company policy checks."
    cited = {c["message"]: c["clause"] for c in rep.get("citations", []) if c.get("clause")}
    reasons = [f"{r} ({cited[r]})" if r in cited else r for r in rep.get("reasons", [])]
    return "The proposal does not pass policy: " + "; ".join(reasons) + ". I will prepare another option."
