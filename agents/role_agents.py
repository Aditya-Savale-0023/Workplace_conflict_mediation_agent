from agents import deliberation, objectives, views
from agents.genai_llm import complete
from agents.nlu_parser import detect_safety
from logic.csp_solver import required_approvals, validate_agreement
from logic.game_theory import power_fairness

TEAM_BAND = 0.05
HR_BAND = 0.05


def _compact_transcript(transcript):
    return "\n".join(f"{m['role']}: {m['text']}" for m in transcript[-16:])


class TeamRepAgent:
    role = "team_representative"

    @staticmethod
    def review(state):
        sc, ag = state["scenario"], state.get("proposed_agreement") or {}
        rep = sc.get("team_representative")
        if not rep or not ag:
            return {"stance": "support", "score": 1.0, "scores": {}, "conditions": [], "source": "code", "weakest": None}
        scores = objectives.team_scores(ag, sc)
        score = objectives.weighted("team_representative", scores, sc)
        cfg = objectives._CFG["team_stance"]
        stance = "support" if score >= cfg["support_at"] else ("oppose" if score < cfg["oppose_below"] else "conditional")
        source = "code"
        if abs(score - cfg["support_at"]) <= TEAM_BAND or abs(score - cfg["oppose_below"]) <= TEAM_BAND:
            options = {k: {"summary": {"support": "support the proposal", "conditional": "support it if the team's conditions are met",
                                       "oppose": "oppose it"}[k], "scores": scores} for k in ("support", "conditional", "oppose")}
            persona = (f"You are {rep['name']}, the team representative. You speak for the team's workload and clarity, not for "
                       f"either party. Your statement: {rep['statement']}")
            stance, source, _ = deliberation.choose("team_representative", persona, views.view_for("team_representative", state),
                                                    options, stance, state, f"{state.get('turn')}:team:{objectives_key(ag)}")
        conditions = []
        needs = rep.get("needs") or {}
        if needs.get("wants_tasks_moved") and not ag.get("tasks_moved"):
            conditions.append("move the tasks the team offered to take, with handover notes")
        if needs.get("needs_named_owner") and scores["ownership"] < 1.0:
            conditions.append("name one owner for what the team is unsure about")
        if scores["runway"] < 0.5:
            conditions.append("allow more time for the team to absorb the change")
        if conditions and stance == "support":
            stance = "conditional"
        return {"stance": stance, "score": round(score, 3), "scores": scores, "conditions": conditions, "source": source,
                "weakest": objectives.describe("team_representative", scores, sc)}


def objectives_key(ag):
    return (ag.get("budget"), ag.get("hours_per_week"), ag.get("deadline_days"), ag.get("tasks_moved", 0))


def team_statement(review, rep):
    if review["stance"] == "support":
        return f"{rep['name']} (team representative): the team can work with this proposal."
    if review["stance"] == "conditional":
        return f"{rep['name']} (team representative): the team can support this if you " + " and ".join(review["conditions"] or ["address the team's concerns"]) + "."
    return (f"{rep['name']} (team representative): the team cannot support this as it stands, it does too little for "
            f"{review['weakest']}." + (" Please " + " and ".join(review["conditions"]) + "." if review["conditions"] else ""))


class HRAgent:
    role = "hr"

    @staticmethod
    def decide(state):
        ag = state.get("proposed_agreement") or {}
        sc, cons = state["scenario"], state["org_constraints"]
        need = required_approvals(ag, cons)
        out = {"needs_finance": "hr_finance" in need, "needs_oversight": "hr_oversight" in need, "required": need,
               "hr_labels": [a for a in need if a != "manager"], "concerns": [], "scores": {}, "team_stance": None, "source": "code"}
        if not state.get("enforce_policy", True):
            return {**out, "approved": True, "kind": "approve", "reasons": []}
        ok, reasons = validate_agreement(ag, cons)
        if not ok:
            return {**out, "approved": False, "kind": "reject", "reasons": reasons}
        fair = power_fairness(ag, sc, cons)
        if fair["favours_senior"]:
            return {**out, "approved": False, "kind": "reject",
                    "reasons": ["the terms put the cost on the lower-authority party"], "concerns": ["equity"]}
        team = TeamRepAgent.review(state)
        resp = ag.get("responsibilities") or sc.get("default_responsibilities") or []
        unresolved = [c for c in sc.get("commitments", []) if c.get("status", "confirmed" if c.get("verified") else "unchecked") in ("unchecked", "unresolved")]
        scores = {"equity": max(0.0, min(1.0, 1.0 - max(0.0, fair["difference"] or 0.0) * 2)) if fair["difference"] is not None else 0.5,
                  "documentation": 1.0 if resp and all(r.get("owner") and r.get("due_days") is not None for r in resp) else 0.3,
                  "team_impact": {"support": 1.0, "conditional": 0.5, "oppose": 0.0}[team["stance"]],
                  "exposure": 1.0 - 0.5 * min(2, len(unresolved)) / 2 if sc.get("commitments") else 1.0}
        score = objectives.weighted("hr", scores, sc)
        thr = objectives._CFG["hr_reject_below"]
        kind, source = ("approve" if score >= thr else "reject"), "code"
        if abs(score - thr) <= HR_BAND:
            options = {k: {"summary": f"{k} the proposal", "scores": scores} for k in ("approve", "reject")}
            persona = ("You are the HR representative. Policy compliance is already confirmed. You weigh equal treatment, written owners "
                       "and dates, the team's stance and unresolved commitments. You do not decide the dispute itself.")
            kind, source, _ = deliberation.choose("hr", persona, views.view_for("hr", state), options, kind, state,
                                                  f"{state.get('turn')}:hr:{objectives_key(ag)}")
        out.update(scores=scores, team_stance=team["stance"], source=source)
        if kind == "reject":
            why = objectives.describe("hr", scores, sc)
            return {**out, "approved": False, "kind": "reject", "reasons": [f"HR is not satisfied on {why}"], "concerns": [why]}
        return {**out, "approved": True, "kind": "approve", "reasons": []}


def team_representative_review(scenario, transcript):
    rep = scenario.get("team_representative")
    prompt = ("You are a neutral team representative in a workplace mediation. Identify workload, "
              "coordination, and communication impacts. Do not infer protected characteristics or "
              "claim unverified facts. Give two concise bullets.")
    context = f"Scenario: {scenario['title']}\nEmployee position: {scenario['employee']['position']}\n" \
              f"Manager position: {scenario['manager']['position']}\n" + \
              (f"Team representative's recorded statement: {rep['statement']}\n" if rep else "") + \
              f"Transcript:\n{_compact_transcript(transcript)}"
    if rep:
        fallback = f"- {rep['name']} (team representative): {rep['statement']}"
    else:
        fallback = ("- This scenario has no team representative. Check whether workload and dependencies are distributed transparently.\n"
                    "- Agree on a shared tracker, named owners, and an early-warning process.")
    return complete(prompt, context, max_tokens=180) or fallback


def hr_policy_review(scenario, agreement, constraints, safety_flag=False):
    if safety_flag:
        return {"approved": False, "reasons": ["Safety/harassment concern requires authorised human review."], "reviewer": "HR"}
    valid, reasons = validate_agreement(agreement, constraints)
    return {"approved": valid, "reasons": reasons, "reviewer": "HR",
            "approvals_required": required_approvals(agreement, constraints) if agreement else []}


def evaluator_review(scenario, transcript, agreement, constraints, safety_flag=False):
    valid, reasons = validate_agreement(agreement, constraints) if agreement else (False, ["No agreement submitted."])
    roles = {m.get("role") for m in transcript}
    safety_language = any(detect_safety(m.get("text", ""))["safety"] for m in transcript
                          if m.get("role") in ("employee", "manager"))
    return {
        "both_parties_heard": "employee" in roles and "manager" in roles,
        "agreement_feasible": valid,
        "constraint_reasons": reasons,
        "safety_escalation_required": bool(safety_flag or safety_language),
        "agreement_has_responsibilities": bool(agreement and agreement.get("responsibilities")),
        "limitations": "Rule-based review is a decision-support signal, not a substitute for HR judgement."
    }
