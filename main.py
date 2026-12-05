import argparse
import copy
import json
from pathlib import Path

from agents import party_agent
from agents.role_agents import TeamRepAgent
from agents.genai_llm import PARTIES, draft_agreement, generate_response, hr_decision, pacing_text, pending_commitment, private_reply, will_disclose
from agents.nlu_parser import extract_intents
from logic import commitments as cmts
from logic.agreement import build_final_agreement, counts_as_acceptance, proposal_key
from logic.csp_solver import build_constraints, required_approvals, validate_agreement, violations
from logic.policy_search import cite, consistency_check, policy_report
from logic.game_theory import power_fairness
from logic.planner import Planner
from logic.search_graph import analyze_claims
from strategy.audit import audit, audit_text
from strategy.pacing import load_best_policy
from strategy.bayes_trust import credibility, doubtful_party, unwilling_party, apply_mediator_effect, prior_for, trust_value, update_trust
from strategy.evaluator import (evaluate, llm_report, manipulation_sensitivity, nlu_report, report_text,
                                save_report, summarize_runs)
from strategy.rl_policy import RLAgent

BASE = Path(__file__).resolve().parent
MAX_TURNS = 80


def load_json(rel):
    return json.loads((BASE / rel).read_text(encoding="utf-8"))


def load_scenarios():
    return load_json("data/scenarios.json")


def new_state(scenario, policies=None):
    policies = policies or load_json("data/org_policies.json")
    scenario = cmts.init_statuses(copy.deepcopy(scenario))
    start = {**{"employee": 0.5, "manager": 0.5}, **scenario.get("initial_trust", {})}
    belief = {p: prior_for(start[p]) for p in start}
    trust = {p: round(trust_value(belief[p]), 3) for p in belief}
    return {
        "phase": "private_interview", "current_speaker": "mediator", "transcript": [],
        "extracted_intents": [], "trust_scores": dict(trust), "trust_belief": belief,
        "willingness": {"employee": 0.5, "manager": 0.5},
        "org_constraints": build_constraints(policies, scenario),
        "proposed_agreement": None,
        "scenario": scenario, "policies": policies, "turn": 0, "trace": [], "rejected_count": 0,
        "current_action": None, "mediator_tactic": None, "safety_flag": False, "status": "running",
        "initial_trust": dict(trust), "constraint_checks": [], "extracted_commitments": [],
        "approvals": [], "claim_report": None, "csp_report": None, "final_agreement": None,
        "acceptances": {}, "acceptance_log": [], "rejected_proposals": [], "proposal_log": [],
        "escalation_reason": None, "disclosed": {}, "party_offers": [], "angry": {}, "heard": {},
    }


def _preset_facts(scenario):
    facts = set()
    if "team_representative" not in scenario:
        facts.add("team_input_collected")
    if not any(c.get("status", "unchecked") == "unchecked" and not c.get("verified")
               for c in scenario.get("commitments", [])):
        facts.add("commitments_verified")
    return facts


WAIT_TACTICS = {"summarize", "ask_clarification", "deescalate", "separate"}
MAX_PACING_STEPS = 2


def _record(state, who):
    if who not in state["approvals"]:
        state["approvals"].append(who)


def run_simulation(state, rl_agent=None, planner=None, on_turn=None, max_turns=MAX_TURNS,
                   pacing=True, enforce_policy=True):
    sc = state["scenario"]
    def next_party():
        _, cm = cmts.next_unchecked(state)
        return cm["by"] if cm else "manager"
    planner = planner or Planner(preset=_preset_facts(sc), commitment_party=next_party)
    rl_agent = rl_agent or RLAgent()
    state["enforce_policy"] = enforce_policy
    trust_collapse_used = False
    while state["status"] == "running" and state["turn"] < max_turns:
        speaker = planner.get_next_speaker(state)
        if speaker is None:
            break
        action, events = state["current_action"], []
        valid = True

        if (pacing and action == "generate_compromises" and state.get("pacing_steps", 0) < MAX_PACING_STEPS):
            used = state.setdefault("gates_used", [])
            tactic, reason, said, target = None, None, None, None
            who = unwilling_party(state)
            if who and f"willingness:{who}" not in used:
                used.append(f"willingness:{who}")
                tactic, reason, target = "separate", f"willingness of the {who} is {state['willingness'][who]:.2f}", who
                said = (f"Before I put any proposal forward I would like a private word with the {who} about "
                        f"what would make a compromise acceptable.")
            else:
                who = doubtful_party(state)
                if who and f"credibility:{who}" not in used:
                    used.append(f"credibility:{who}")
                    tactic, reason = "ask_clarification", f"credibility of the {who} is {credibility(state, who):.2f}"
                    said = (f"Before I propose anything I need to see the records behind the {who}'s account, "
                            f"because the evidence does not yet support all of it.")
            if tactic is None:
                tactic = rl_agent.choose_action(state)
            if tactic in WAIT_TACTICS:
                state["mediator_tactic"] = tactic
                apply_mediator_effect(state, tactic)
                if tactic == "deescalate":
                    state["angry"] = {p: False for p in PARTIES}
                elif tactic == "summarize":
                    for p in PARTIES:
                        state["heard"][p] = state["heard"].get(p, 0.0) + 0.5
                state["pacing_steps"] = state.get("pacing_steps", 0) + 1
                state["transcript"].append({"role": "mediator", "text": said or pacing_text(tactic, state), "action": "pacing"})
                if tactic == "separate":
                    target = target or min(PARTIES, key=lambda p: state["trust_scores"][p])
                    state["heard"][target] = state["heard"].get(target, 0.0) + 1.0
                    state["angry"][target] = False
                    reply, limit = private_reply(target, state)
                    state["transcript"].append({"role": target, "text": reply, "action": "pacing"})
                    if limit is not None:
                        state["disclosed"][target] = limit
                state["turn"] += 1
                state["trace"].append({"turn": state["turn"], "speaker": "mediator", "action": "pacing",
                                       "phase": state["phase"], "tactic": tactic, "events": "", "gate": reason,
                                       "trust_employee": state["trust_scores"]["employee"],
                                       "trust_manager": state["trust_scores"]["manager"]})
                if on_turn:
                    on_turn(state)
                continue

        if action == "collect_records":
            state["policy_report"] = policy_report(state)
        if action == "identify_disputed_facts":
            state["claim_report"] = analyze_claims(state)
        no_fit = False
        if action == "generate_compromises":
            state["proposed_agreement"] = draft_agreement(state)
            state["acceptances"] = {}
            no_fit = bool(state["proposal_log"][-1].get("blocked_by_disclosed_limits"))
        if action == "verify_constraints":
            policy_reasons, fair, found = [], None, []
            state["policy_report"] = policy_report(state, state["proposed_agreement"])
            if enforce_policy:
                found = violations(state["proposed_agreement"], state["org_constraints"])
                policy_reasons = [msg for _, msg in found]
                fair = power_fairness(state["proposed_agreement"], sc, state["org_constraints"])
            reasons = list(policy_reasons)
            if fair and fair["favours_senior"]:
                junior = "employee" if fair["senior"] == "manager" else "manager"
                reasons.append(f"the terms put the cost on the lower-authority party: the {junior} gives up "
                               f"{fair['regret'][junior]:.0%} of the available gain, the {fair['senior']} "
                               f"{fair['regret'][fair['senior']]:.0%}")
            valid = not reasons
            citations = cite(found, state["policy_report"])
            state["csp_report"] = {"valid": valid, "reasons": reasons, "fairness": fair, "citations": citations}
            state["constraint_checks"].append({"turn": state["turn"], "agreement": dict(state["proposed_agreement"]),
                                               "valid": valid, "reasons": reasons,
                                               "policy_reasons": policy_reasons, "fairness": fair, "citations": citations})
        if action == "hr_review" and sc.get("team_representative"):
            state["current_action"] = "team_review"
            review = state["team_review"] = TeamRepAgent.review(state)
            state["transcript"].append({"role": "team_representative", "text": generate_response("team_representative", state),
                                        "action": "team_review", "stance": review["stance"]})
            state["current_action"] = action
        asking = None
        if action == "verify_commitments":
            asking, _ = cmts.next_unchecked(state)
            state["asking_commitment"] = asking
        if speaker == "mediator":
            tactic = "escalate" if action == "escalate_to_human" else rl_agent.choose_action(state)
            state["mediator_tactic"] = tactic
            apply_mediator_effect(state, tactic)

        confirms = (action == "verify_commitments" and speaker in PARTIES
                    and pending_commitment(state, speaker) is not None and will_disclose(state, speaker))
        decision = party_agent.decide(speaker, state) if (speaker in PARTIES and action == "joint_negotiation") else None
        if decision and decision["kind"] == "counter":
            state["party_offers"].append({"by": speaker, "turn": state["turn"], "terms": decision["counter"]})
        audit_result = None
        if speaker == "evaluator":
            audit_result = state["audit"] = audit(state)
            text = audit_text(audit_result)
        else:
            text = generate_response(speaker, state)
        if no_fit:
            text = ("From what each of you has told me, there is no agreement that fits both of your limits and the policy. "
                    "I will not put an offer on the table that one of you has already said you cannot accept, so I am passing this to a human.")
            events.append("deadlock")
        state["transcript"].append({"role": speaker, "text": text, "action": action})
        intents = extract_intents(text)
        state["extracted_intents"].append({"speaker": speaker, **intents})
        if audit_result is not None and not audit_result["passed"]:
            events.append("audit_failed")
        if action == "verify_commitments" and speaker in PARTIES and asking is not None:
            if intents["intent"] == "disagree" and intents["intent_source"] == "rules":
                cmts.record_check(state, asking, "denied")
            elif confirms:
                cmts.record_check(state, asking, "confirmed")
                state["org_constraints"] = build_constraints(state["policies"], sc)
            else:
                cmts.record_evasion(state, asking)
            if cmts.unchecked(state):
                events.append("commitment_pending")
        if speaker in PARTIES:
            if action.startswith("private_interview"):
                state["angry"][speaker] = intents["intent"] in ("blame", "threat", "refuse") or intents["sentiment"] < -0.3
            if intents["commitment"]:
                state["extracted_commitments"].append({"speaker": speaker, "turn": state["turn"], **intents["commitment"]})
            update_trust(state, intents)
            model_report = intents["intent_source"] == "model" and intents["intent"] == "harassment_claim"
            if intents["safety"] or model_report:
                state["safety_flag"] = True
                state["safety_source"] = "rules" if intents["safety"] else "model"
                events.append("safety_flag")
            if action == "joint_negotiation":
                ok = counts_as_acceptance(intents, state["proposed_agreement"])
                state["acceptances"][speaker] = proposal_key(state["proposed_agreement"]) if ok else None
                state["acceptance_log"].append({"turn": state["turn"], "party": speaker, "intent": intents["intent"],
                                                "acceptance": intents["acceptance"], "counted": ok})
                if not ok:
                    events.append("proposal_rejected")
            if min(state["trust_scores"].values()) < 0.2 and not trust_collapse_used:
                trust_collapse_used = True
                events.append("trust_collapsed")

        if action == "verify_constraints" and not valid:
            events.append("csp_invalid")
        if action == "hr_review":
            decision = hr_decision(state)
            if not decision["approved"]:
                events.append("hr_rejected")
            elif decision["hr_labels"]:
                if intents["explicit_accept"]:
                    for label in decision["hr_labels"]:
                        _record(state, label)
                else:
                    events.append("hr_rejected")
        if action == "obtain_approval":
            if intents["explicit_accept"]:
                _record(state, "manager")
            else:
                events.append("proposal_rejected")
        if action == "document_commitments" and not events:
            doc = build_final_agreement(state, approvals=state["approvals"])
            if doc["approvals_pending"] or doc["acceptance_missing"]:
                events.append("proposal_rejected")
            else:
                state["final_agreement"] = doc
        if {"proposal_rejected", "csp_invalid", "hr_rejected"} & set(events):
            if state.get("proposed_agreement"):
                state["rejected_proposals"].append(dict(state["proposed_agreement"]))
            state["acceptances"] = {}
            state["rejected_count"] += 1
            if state["rejected_count"] >= 4:
                events.append("deadlock")
            state["approvals"] = []
            state["pacing_steps"] = 0

        state["turn"] += 1
        state = planner.check_transitions(state, events)
        state["trace"].append({"turn": state["turn"], "speaker": speaker, "action": action,
                               "phase": state["phase"], "tactic": state["mediator_tactic"],
                               "events": ",".join(events), "trust_employee": state["trust_scores"]["employee"],
                               "trust_manager": state["trust_scores"]["manager"]})
        if on_turn:
            on_turn(state)
    if state["status"] == "running":
        state["status"] = "stopped"
    return state


def run_and_report(scenario, rl_agent=None, use_llm_review=False):
    state = run_simulation(new_state(scenario), rl_agent=rl_agent)
    text = report_text(state)
    if use_llm_review:
        text += "\n\nLLM evaluator:\n" + llm_report(state)
    save_report(state, text)
    return state, text


def default_agent():
    return load_best_policy(RLAgent())


def main():
    ap = argparse.ArgumentParser(description="Workplace conflict-mediation agent")
    ap.add_argument("--scenario", default="S1")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--llm-review", action="store_true", help="add the LLM evaluator if a backend is configured")
    args = ap.parse_args()
    rl = default_agent()
    scenarios = load_scenarios() if args.all else [s for s in load_scenarios() if s["id"] == args.scenario]
    states = []
    for sc in scenarios:
        state, text = run_and_report(sc, rl, args.llm_review)
        states.append(state)
        print(f"\n=== {sc['id']} {sc['title']} ===")
        for m in state["transcript"]:
            print(f"[{m['role']}] {m['text']}")
        print("\n" + text)
    if args.all:
        rows, summary = summarize_runs(states)
        print("\n=== Summary across scenarios ===")
        for r in rows:
            print(f"{r['id']} {r['category']:<24} {r['outcome']:<22} compliant={r['policy_compliant']!s:<5} "
                  f"regret_diff={r['regret_difference']} favours_senior={r['favours_senior']} unresolved={r['unresolved']}")
        print(summary)
        for label, both in nlu_report().items():
            print(f"NLU, {label}: intent accuracy rules {both['rules']['intent_accuracy']}, rules+model {both['hybrid']['intent_accuracy']} (n={both['rules']['n']})")
        trials = manipulation_sensitivity(load_scenarios(), load_json("data/org_policies.json"))
        changed = [r for r in trials if r["proposal_changed"]]
        print(f"Understated limits changed the chosen proposal in {len(changed)} of {len(trials)} trials.")
        from strategy.audit import counterfactual_audit
        runner = lambda sc: run_simulation(new_state(sc), rl_agent=rl)
        same_names, shifts = 0, []
        resolved = [s for s in states if s["status"] == "resolved"]
        for st in resolved:
            rows_cf = counterfactual_audit(st["scenario"], runner)
            same_names += rows_cf[0]["outcome_same"] and rows_cf[0]["terms_same"]
            shifts += [r["advantage_to_aggressor"] for r in rows_cf[1:] if r["advantage_to_aggressor"] is not None]
        if resolved:
            print(f"Counterfactual audit: names swapped gave the same outcome and terms in {same_names} of {len(resolved)} resolved scenarios. "
                  f"Making one party's opening harsher changed the share of the gain it gave up by {sum(shifts) / max(1, len(shifts)):+.2f} on average "
                  f"(positive would mean aggression was rewarded; n={len(shifts)}).")


if __name__ == "__main__":
    main()
