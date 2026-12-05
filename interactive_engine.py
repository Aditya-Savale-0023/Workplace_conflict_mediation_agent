from __future__ import annotations

import copy
import re

from agents.genai_llm import FINALITY, complete, find_leak, generate_response
from agents.nlu_parser import extract_intents
from agents.role_agents import evaluator_review, hr_policy_review, team_representative_review
from logic import commitments as cmts
from logic.agreement import (acceptance_scope, acceptance_status, build_final_agreement, proposal_key,
                             resolve_responsibilities)
from logic.csp_solver import build_constraints, required_approvals, validate_agreement
from logic.game_theory import bargain, candidate_pool, choose_proposal, power_fairness
from logic.search_graph import analyze_claims
from strategy.audit import audit_interactive, audit_text
from strategy.bayes_trust import init_beliefs, update_trust

PARTIES = ("employee", "manager")


def create_session(scenario, policies):
    scenario = cmts.init_statuses(copy.deepcopy(scenario))
    state = {
        "scenario": scenario, "policies": policies,
        "org_constraints": build_constraints(policies, scenario),
        "transcript": [], "trace": [], "status": "running", "phase": "private_interview",
        "turn": 0, "safety_flag": scenario.get("category") == "safety", "escalation_reason": None,
        "trust_scores": {"employee": .5, "manager": .5}, "current_speaker": None,
        "proposed_agreement": None, "final_agreement": None, "constraint_checks": [],
        "claim_report": analyze_claims({"scenario": scenario}), "rejected_count": 0,
        "approvals": [], "acceptances": {}, "acceptance_log": [], "team_input": None,
        "llm_calls": 0, "llm_fallbacks": [],
        "manager_approved": False, "hr_approved": False,
    }
    init_beliefs(state)
    if state["safety_flag"]:
        _escalate(state)
        state["transcript"].append({"role": "mediator", "text": "This scenario contains a serious safety concern. I am escalating it for authorised human/HR review. I will not attempt to negotiate away a safety concern."})
    else:
        state["transcript"].append({"role": "mediator", "text": f"Welcome to the mediation for: {scenario['title']}. You can participate as the employee or manager. Please describe your concern. I will distinguish stated facts from uncertain interpretations and validate any agreement against policy."})
    return state


ESCALATION_MESSAGES = {
    "safety": "Escalated for a safety or misconduct concern. Negotiation is paused; an authorised human/HR representative must review it.",
    "deadlock": "Escalated for deadlock: no feasible agreement exists within the policy limits. No safety concern was detected; a human decides what happens next.",
    "audit": "Escalated because the independent evaluator rejected the outcome. No agreement was documented; a human must review the findings below.",
    "policy": "Escalated for an organisational policy violation. No agreement was documented; a human must review it against the policy.",
}
UNKNOWN_ESCALATION = "Escalated: human review is required. The reason was not recorded."


def escalation_message(state):
    return ESCALATION_MESSAGES.get(state.get("escalation_reason"), UNKNOWN_ESCALATION)


def _escalate(state, reason="safety"):
    state["status"], state["phase"], state["escalation_reason"] = "escalated", "escalating", reason
    if reason == "safety":
        state["safety_flag"] = True


def _status_reply(state, user_role, intent, scope):
    if intent["safety"]:
        return "Thank you for raising this. I will not make assumptions or attempt to mediate away a serious concern. This requires review by an authorised human/HR representative."
    ag = state.get("proposed_agreement")
    if ag is None:
        if intent["acceptance"] != "none" or intent["intent"] == "accept":
            return "I have noted what you said, but there is no proposal on the table for you to accept yet. I will say so when there is one."
        return "I have noted that. There is no proposal on the table yet, so nothing has been accepted or refused."
    accepted, missing = acceptance_status(state)
    if user_role in accepted:
        tail = ("Both of you have now accepted these exact terms. Next come the policy check, the commitment checks and the approvals."
                if not missing else f"I still need an explicit yes from the {missing[0]}.")
        return f"I have recorded the {user_role}'s acceptance of the complete proposal. {tail}"
    if scope == "partial":
        return (f"I have recorded that the {user_role} accepts part of the terms. That is not an acceptance of the agreement. "
                "To accept, say that you accept the complete proposal: budget, hours, deadline and responsibilities.")
    if scope == "conflict":
        return f"I have recorded that the {user_role} named different terms from the ones on the table. That is a counter-offer, not an acceptance. Which numbers should change?"
    if intent["acceptance"] == "conditional":
        return (f"I have recorded that the {user_role} would agree on a condition ({intent['condition'] or 'not stated clearly'}). "
                "That is not yet an acceptance. Can the other party meet the condition, or should we change the terms?")
    if intent["acceptance"] == "partial":
        return f"I have recorded that the {user_role} accepts part of the terms but not all of them. Which part needs to change?"
    if intent["intent"] in ("refuse", "disagree", "threat"):
        return (f"I have recorded that the {user_role} does not accept the terms as they stand, so nothing is accepted from the {user_role} at the moment. "
                "Could you name the one condition that most needs to change?")
    return "I have noted what you said. Nothing has been accepted or approved yet."


def _fallback_response(state, user_role, intent, scope="none"):
    if intent["safety"] or state.get("proposed_agreement") is not None or intent["acceptance"] != "none" \
            or intent["intent"] in ("accept", "refuse", "disagree", "threat"):
        return _status_reply(state, user_role, intent, scope)
    if intent.get("safety_unclear"):
        return ("You mentioned something that could be a safety or misconduct concern, but it sounded hypothetical. "
                "Has something like that actually happened? If it has, I will pass it to an authorised human straight away.")
    return "Thank you. I have recorded your perspective as a participant statement, not as independently verified fact. What specific change would help address your concern while keeping the resolution workable for both parties?"


def _mediator_prompt(state, role, message, intent):
    sc = state["scenario"]
    recent = "\n".join(f"{m['role']}: {m['text']}" for m in state["transcript"][-12:])
    return ("You are an impartial workplace conflict mediator. Keep replies to 2-4 sentences. "
            "Never reveal hidden_goal or private_info. Do not invent evidence or state an inference as fact. "
            "Ask one useful question, reflect both parties fairly, and avoid coercion. If the message alleges "
            "harassment, discrimination, threats, assault, retaliation, or danger, recommend human HR review. "
            "Do not declare an agreement final unless policy and approval checks have passed.\n"
            f"Scenario: {sc['title']}\nEmployee position (stated): {sc['employee']['position']}\n"
            f"Manager position (stated): {sc['manager']['position']}\n"
            f"Latest speaker role: {role}\nLatest NLU labels: {intent}\n"
            f"Conversation:\n{recent}\nLatest message: {message}")


_CLAIMS_RECORD = re.compile(r"(?:recorded|noted|logged|registered|confirmed|received)\b[^.]{0,50}\b(?:accept\w*|agree\w*|approv\w*)"
                            r"|\b(?:you|he|she|they)\b[^.]{0,15}\b(?:have|has|'ve) (?:now )?(?:accepted|agreed|approved)\b"
                            r"|\byou (?:accepted|agreed|approved)\b|\bthank you for (?:accepting|agreeing)\b")
_CLAIMS_BOTH = re.compile(r"\b(?:both|all) (?:of )?(?:you|parties|sides)\b[^.]{0,30}\b(?:accept\w*|agree\w*)"
                          r"|\b(?:everyone|both) (?:has |have )?(?:accepted|agreed)\b|\bagreement (?:is |has been )?reached\b")
_CLAIMS_APPROVAL = re.compile(r"\b(?:approved|approval (?:is |has been )?(?:given|granted|recorded|complete)|signed off|documented)\b")


def validate_mediator_reply(text, state, role=None):
    if len(text) > 700:
        return "too long"
    leak = find_leak(text, state["scenario"])
    if leak:
        return leak
    low = text.lower().replace(",", "")
    if state.get("status") != "resolved" and FINALITY.search(low):
        return "declares the agreement final before approvals"
    low = re.sub(r"[^.]*\b(?:not|nothing|never|no one|nobody)\b[^.]*\b(?:accept\w*|agree\w*|approv\w*)\b[^.]*\.?", "", low)
    accepted, missing = acceptance_status(state)
    if _CLAIMS_BOTH.search(low) and (missing or state.get("proposed_agreement") is None):
        return "claims both parties accepted, but the records do not show it"
    if _CLAIMS_RECORD.search(low) and (state.get("proposed_agreement") is None or (role and role not in accepted)):
        return "claims an acceptance or approval that is not recorded"
    if _CLAIMS_APPROVAL.search(low) and state.get("status") != "resolved":
        return "claims an approval or documentation that has not happened"
    return None


def _track_acceptance(state, role, intent):
    ag = state.get("proposed_agreement")
    scope = acceptance_scope(intent, ag)
    counted = scope == "whole"
    if counted:
        state["acceptances"][role] = proposal_key(ag)
    elif intent["intent"] in ("refuse", "disagree", "threat") or intent["acceptance"] in ("conditional", "partial") \
            or scope in ("partial", "conflict"):
        state["acceptances"].pop(role, None)
    if ag is not None or intent["acceptance"] != "none":
        state["acceptance_log"].append({"turn": state["turn"], "party": role, "intent": intent["intent"],
                                        "acceptance": intent["acceptance"], "scope": scope, "counted": counted,
                                        "proposal_on_table": ag is not None})
    return scope


def _update_phase(state):
    spoke = {m["role"] for m in state["transcript"]}
    if state.get("proposed_agreement"):
        state["phase"] = "joint_negotiation"
    elif set(PARTIES) <= spoke:
        state["phase"] = "generate_compromise"


def submit_message(state, role, message):
    if role not in PARTIES:
        raise ValueError("role must be 'employee' or 'manager'")
    if state["status"] != "running":
        return state
    message = (message or "").strip()
    if not message:
        return state
    state["current_speaker"] = role
    state["transcript"].append({"role": role, "text": message})
    intent = extract_intents(message)
    state.setdefault("extracted_intents", []).append({"speaker": role, **intent})
    update_trust(state, intent)
    state["turn"] += 1
    model_report = intent.get("intent_source") == "model" and intent.get("intent") == "harassment_claim"
    if intent["safety"] or model_report:
        _escalate(state)
        reply = "A serious safety or misconduct concern has been raised. I am pausing negotiation and escalating this case to an authorised human/HR representative. Please use the organisation's established reporting and safety process."
    else:
        scope = _track_acceptance(state, role, intent)
        _update_phase(state)
        consent = intent["acceptance"] != "none" or intent["intent"] in ("accept", "refuse", "disagree", "threat")
        if consent or intent.get("safety_unclear"):
            reply = _fallback_response(state, role, intent, scope)
        else:
            reply = complete(
                "You are a privacy-conscious, neutral workplace mediator. Follow the supplied system instructions exactly.",
                _mediator_prompt(state, role, message, intent), max_tokens=220, temperature=.25)
            problem = None
            if reply:
                state["llm_calls"] += 1
                problem = validate_mediator_reply(reply, state, role)
            if not reply or problem:
                state["llm_fallbacks"].append({"turn": state["turn"], "reason": problem or "local model unavailable; offline response used"})
                reply = _fallback_response(state, role, intent, scope)
    state["transcript"].append({"role": "mediator", "text": reply})
    state["trace"].append({"turn": state["turn"], "speaker": role, "action": "interactive_message",
        "intent": intent["intent"], "acceptance": intent["acceptance"], "safety": intent["safety"],
        "trust_employee": state["trust_scores"]["employee"], "trust_manager": state["trust_scores"]["manager"]})
    return state


def recommend_tactic(state, agent):
    _update_phase(state)
    return agent.choose_action(state)


def _set_proposal(state, agreement):
    if proposal_key(agreement) != proposal_key(state.get("proposed_agreement")):
        state["acceptances"] = {}
    state["proposed_agreement"] = dict(agreement or {})


def suggest_agreement(state):
    if state.get("status") != "running" or state.get("safety_flag"):
        return None
    sc, c = state["scenario"], state["org_constraints"]
    pool = [o for o in list(sc.get("options", [])) + candidate_pool(sc, c)
            if validate_agreement(o, c)[0] and not power_fairness(o, sc, c)["favours_senior"]]
    selected = choose_proposal(pool, sc, c)
    if selected:
        _set_proposal(state, selected)
        _update_phase(state)
    return selected


def negotiation_outline(state, rounds=3):
    sc, c = state["scenario"], state["org_constraints"]
    return bargain(candidate_pool(sc, c), sc, rounds=rounds)


def validate_proposal(state, agreement):
    c = state["org_constraints"]
    _, policy_reasons = validate_agreement(agreement, c)
    fair = power_fairness(agreement, state["scenario"], c) if not policy_reasons else None
    reasons = list(policy_reasons)
    if fair and fair["favours_senior"]:
        junior = "employee" if fair["senior"] == "manager" else "manager"
        reasons.append(f"the terms put the cost on the lower-authority party: the {junior} gives up "
                       f"{fair['regret'][junior]:.0%} of the available gain, the {fair['senior']} {fair['regret'][fair['senior']]:.0%}")
    check = {"turn": state["turn"], "agreement": dict(agreement or {}), "valid": not reasons, "reasons": reasons,
             "policy_reasons": policy_reasons, "fairness": fair,
             "required_approvals": required_approvals(agreement, c),
             "requires_hr_approval": any(a != "manager" for a in required_approvals(agreement, c))}
    state["constraint_checks"].append(check)
    _set_proposal(state, agreement)
    return check


def commitment_questions(state):
    out = []
    for i, cm in cmts.unchecked(state):
        who = state["scenario"][cm["by"]]["name"]
        out.append((i, f"{who} ({cm['by']}): '{cm['text']}' is not documented. Was it said, and on what terms?"))
    return out


def record_commitment_check(state, index, outcome):
    cm = cmts.record_check(state, index, outcome)
    state["org_constraints"] = build_constraints(state["policies"], state["scenario"])
    state["transcript"].append({"role": "mediator", "text": f"Recorded: the commitment '{cm['text']}' is {outcome}."})
    return cm


def collect_team_input(state):
    rep = state["scenario"].get("team_representative")
    if not rep:
        return None
    if state.get("team_input"):
        return state["team_input"]
    previous = state.get("current_action")
    state["current_action"] = "team_input"
    text = generate_response("team_representative", state)
    state["current_action"] = previous
    state["transcript"].append({"role": "team_representative", "text": text})
    state["team_input"] = text
    return text


def readiness(state):
    ag = state.get("proposed_agreement")
    if state.get("safety_flag"):
        return ["Safety concern requires human review; agreement cannot be approved."]
    if not ag:
        return ["No proposal is on the table."]
    out = []
    ok, reasons = validate_agreement(ag, state["org_constraints"])
    out += reasons
    if ok:
        fair = power_fairness(ag, state["scenario"], state["org_constraints"])
        if fair["favours_senior"]:
            out.append("The terms put most of the cost on the lower-authority party.")
    _, problems = resolve_responsibilities(ag, state["scenario"])[1:]
    out += problems
    _, missing = acceptance_status(state)
    if missing:
        out.append("Explicit acceptance is missing from: " + ", ".join(missing)
                   + ". Each must say an unconditional yes to these exact terms in the conversation.")
    pending = cmts.unchecked(state)
    if pending:
        out.append("Earlier commitments not checked yet: " + "; ".join(cm["text"] for _, cm in pending))
    if state["scenario"].get("team_representative") and not state.get("team_input"):
        out.append("The team representative has not been heard yet.")
    return out


def approve_agreement(state, manager_approved=False, hr_approved=False):
    agreement = state.get("proposed_agreement")
    if state.get("safety_flag"):
        return {"approved": False, "reasons": ["Safety concern requires human review; agreement cannot be approved."]}
    if not agreement:
        return {"approved": False, "reasons": ["No proposal is on the table."]}
    validate_proposal(state, agreement)
    reasons = readiness(state)
    needed = required_approvals(agreement, state["org_constraints"])
    if not manager_approved:
        reasons.append("Manager approval is required.")
    if any(a != "manager" for a in needed) and not hr_approved:
        reasons.append("HR approval is required (" + ", ".join(a for a in needed if a != "manager") + ").")
    if reasons:
        return {"approved": False, "reasons": reasons}
    approvals = list(needed)
    provisional = build_final_agreement({**state, "policy_report": _policy_report(state, agreement)}, approvals=approvals)
    result = state["audit"] = audit_interactive(state, agreement, provisional_agreement=provisional)
    state["audit_warnings"] = list(result["warnings"])
    if not result["passed"]:
        csp_failure = any(f["check"] == "csp" for f in result["blocking"])
        _escalate(state, "policy" if csp_failure else "audit")
        state["final_agreement"] = None
        text = "Evaluator review: I cannot clear this outcome: " + "; ".join(f["detail"] for f in result["blocking"]) + "."
        state["transcript"].append({"role": "evaluator", "text": text, "action": "evaluator_audit"})
        return {"approved": False, "escalated": True, "reasons": [f["detail"] for f in result["blocking"]],
                "audit": result, "warnings": result["warnings"]}
    state["manager_approved"], state["hr_approved"] = True, bool(hr_approved or len(needed) == 1)
    state["approvals"] = approvals
    state["policy_report"] = _policy_report(state, agreement)
    state["final_agreement"] = build_final_agreement(state, approvals=state["approvals"])
    state["transcript"].append({"role": "evaluator", "action": "evaluator_audit",
                                "text": audit_text(result)})
    state["status"], state["phase"] = "resolved", "documented"
    return {"approved": True, "reasons": [], "audit": result, "warnings": result["warnings"]}


def _policy_report(state, agreement):
    from logic.policy_search import policy_report
    try:
        return policy_report(state, agreement)
    except Exception:
        return []


def helper_reviews(state):
    sc = state["scenario"]
    return {
        "team_representative": team_representative_review(sc, state["transcript"]),
        "hr_policy": hr_policy_review(sc, state.get("proposed_agreement"), state["org_constraints"], state.get("safety_flag", False)),
        "evaluator": evaluator_review(sc, state["transcript"], state.get("proposed_agreement"), state["org_constraints"], state.get("safety_flag", False)),
    }
