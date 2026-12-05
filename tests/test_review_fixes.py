from agents.genai_llm import acceptance_text
import copy
import json
from pathlib import Path

import main
from agents import genai_llm
from agents.nlu_parser import detect_safety, extract_intents
from agents.role_agents import evaluator_review
from interactive_engine import (validate_mediator_reply, approve_agreement, collect_team_input, commitment_questions, create_session,
                                readiness, record_commitment_check, submit_message, validate_proposal)
from logic import commitments as cmts
from logic.agreement import acceptance_scope, counts_as_acceptance, parse_responsibilities, proposal_key
from logic.csp_solver import build_constraints, required_approvals, validate_agreement
from logic.game_theory import bargain, power_fairness
from logic.planner import Planner
from main import load_scenarios, new_state, run_simulation
from strategy.evaluator import evaluate, nlu_accuracy, report_text, summarize_runs
from strategy.rl_policy import RLAgent


def say_yes(state, role):
    submit_message(state, role, acceptance_text(state["proposed_agreement"]))

BASE = Path(__file__).resolve().parents[1]
POLICIES = json.loads((BASE / "data/org_policies.json").read_text(encoding="utf-8"))
SC = {s["id"]: s for s in load_scenarios()}
RL = RLAgent(episodes=1500)


def run(sc, **kw):
    return run_simulation(new_state(sc), rl_agent=RL, **kw)


def offline(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)


def test_a_reply_that_is_not_a_yes_does_not_count_as_agreement(monkeypatch):
    real = main.generate_response
    first = {"done": False}

    def fake(who, st):
        if who == "employee" and st["current_action"] == "joint_negotiation" and not first["done"]:
            first["done"] = True
            return "I have nothing to add."
        return real(who, st)
    monkeypatch.setattr(main, "generate_response", fake)
    st = run(SC["S2"])
    assert st["acceptance_log"][0]["counted"] is False and st["rejected_count"] >= 1
    assert st["final_agreement"]["accepted_by"] == ["employee", "manager"]


def test_conditional_yes_is_logged_and_the_proposal_is_not_agreed(monkeypatch):
    real = main.generate_response
    seen = {"n": 0}

    def fake(who, st):
        if who == "manager" and st["current_action"] == "joint_negotiation" and seen["n"] == 0:
            seen["n"] += 1
            return "I agree if the deadline moves to 30 days."
        return real(who, st)
    monkeypatch.setattr(main, "generate_response", fake)
    st = run(SC["S2"])
    row = next(r for r in st["acceptance_log"] if r["party"] == "manager")
    assert row["acceptance"] == "conditional" and row["counted"] is False


def test_only_a_yes_to_the_whole_package_counts():
    proposal = {"budget": 3500, "hours_per_week": 42, "deadline_days": 14, "tasks_moved": 4}
    whole = ("I accept the complete proposed agreement.", "That works for me.", acceptance_text(proposal),
             "I agree to 3500, 42 hours, 14 days and 4 tasks.")
    not_whole = {
        "I agree to 42 hours per week.": "partial",
        "I agree to a budget of 3500.": "partial",
        "I agree to 42 hours and 14 days.": "partial",
        "I agree to the hours.": "partial",
        "I agree to 42 hours, but the budget must stay below 1000.": "none",
        "I agree to 42 hours and 9000 budget.": "conflict",
        "I agree to 38 hours per week.": "conflict",
        "I agree if the budget is 3500.": "none",
        "I agree with the hours but not the budget.": "none",
        "Okay.": "none",
    }
    for text in whole:
        assert acceptance_scope(extract_intents(text), proposal) == "whole", text
        assert counts_as_acceptance(extract_intents(text), proposal), text
    for text, scope in not_whole.items():
        assert acceptance_scope(extract_intents(text), proposal) == scope, text
        assert not counts_as_acceptance(extract_intents(text), proposal), text
    assert not counts_as_acceptance(extract_intents("I accept the complete agreement."), None)


def test_a_yes_to_one_term_each_does_not_finish_the_agreement(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    validate_proposal(state, {"budget": 900, "hours_per_week": 40, "deadline_days": 7,
                              "responsibilities": "manager: publish the rota, 3 days"})
    submit_message(state, "employee", "I agree to 40 hours per week.")
    submit_message(state, "manager", "I agree to a budget of 900.")
    assert state["acceptances"] == {}
    assert state["acceptance_log"][-1]["scope"] == "partial"
    assert not approve_agreement(state, True, False)["approved"]
    reply = state["transcript"][-1]["text"]
    assert "part of the terms" in reply and "complete" in reply


def test_every_resolved_agreement_records_both_acceptances():
    for sid, sc in SC.items():
        if sc["category"] == "safety" or sid == "S10":
            continue
        st = run(sc)
        assert st["final_agreement"]["accepted_by"] == ["employee", "manager"], sid
        assert st["final_agreement"]["acceptance_missing"] == [], sid


def test_interactive_agreement_needs_a_yes_from_each_party(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    submit_message(state, "employee", "That works for me.")
    assert state["acceptances"] == {}
    ag = {"budget": 900, "hours_per_week": 40, "deadline_days": 7, "responsibilities": "both: review the rota, 7 days"}
    validate_proposal(state, ag)
    say_yes(state, "employee")
    assert not approve_agreement(state, True, False)["approved"]
    submit_message(state, "manager", "I agree if Mira also shares the rota.")
    assert "manager" not in state["acceptances"]
    say_yes(state, "manager")
    assert approve_agreement(state, True, False)["approved"]


def test_changing_the_terms_clears_acceptance(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    ag = {"budget": 900, "hours_per_week": 40, "deadline_days": 7}
    validate_proposal(state, ag)
    say_yes(state, "employee")
    say_yes(state, "manager")
    validate_proposal(state, {**ag, "deadline_days": 21})
    assert state["acceptances"] == {}
    assert any("Explicit acceptance" in r for r in approve_agreement(state, True, False)["reasons"])


def test_a_refusal_withdraws_an_earlier_yes(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    validate_proposal(state, {"budget": 900, "hours_per_week": 40, "deadline_days": 7})
    say_yes(state, "employee")
    assert "employee" in state["acceptances"]
    submit_message(state, "employee", "On reflection I do not agree with this.")
    assert "employee" not in state["acceptances"]


def test_negated_agreement_is_a_refusal():
    for t in ("I do not agree with this proposal.", "I can't agree to that.", "I'm not happy with 45 hours.",
              "That doesn't work for me.", "I don't think that works."):
        r = extract_intents(t)
        assert r["intent"] == "refuse" and r["acceptance"] == "none", t


def test_conditional_and_partial_yes_are_not_acceptance():
    assert extract_intents("I agree if the deadline moves.")["acceptance"] == "conditional"
    assert extract_intents("I think that works, but only if Karan sends the data.")["acceptance"] == "conditional"
    assert extract_intents("I agree with the hours but not the budget.")["acceptance"] == "partial"
    assert extract_intents("That works for me.")["acceptance"] == "full"


def test_negated_safety_words_do_not_escalate_but_own_negation_does():
    for t in ("I was not harassed, this is about the schedule.", "Nobody has threatened me.",
              "It is not discrimination, just a scheduling mistake.", "I'm afraid I can't make Thursday."):
        assert not detect_safety(t)["safety"], t
    for t in ("I don't feel safe working with him.", "He keeps shouting at me in meetings.",
              "I felt discriminated against in the promotion round.", "He retaliated after I complained."):
        assert detect_safety(t)["safety"], t


def test_one_safety_detector_is_used_by_the_engine_the_loop_and_the_evaluator(monkeypatch):
    offline(monkeypatch)
    cases = {"I was not harassed, only the hours bother me.": False, "He retaliated after I complained.": True}
    for text, expected in cases.items():
        state = create_session(SC["S2"], POLICIES)
        submit_message(state, "employee", text)
        engine = state["status"] == "escalated"
        review = evaluator_review(SC["S2"], [{"role": "employee", "text": text}], None, state["org_constraints"])
        assert engine == expected == review["safety_escalation_required"], text


def test_adversarial_nlu_set_scores():
    r = nlu_accuracy(BASE / "data/nlu_adversarial.json")
    assert r["intent_accuracy"] >= 0.9 and r["acceptance_accuracy"] == 1.0 and r["safety_accuracy"] >= 0.95


def test_each_commitment_gets_its_own_question_before_any_proposal():
    st = run(SC["S9"])
    verify = [t for t in st["trace"] if t["action"] == "verify_commitments"]
    asked = [t["speaker"] for t in verify if t["speaker"] != "mediator"]
    assert [a for i, a in enumerate(asked) if i == 0 or a != asked[i - 1]] == ["manager", "employee"]
    assert all(c["status"] in ("confirmed", "denied", "unresolved") for c in st["scenario"]["commitments"])
    acts = [t["action"] for t in st["trace"]]
    assert max(i for i, a in enumerate(acts) if a == "verify_commitments") < acts.index("generate_compromises")


def test_an_evasive_party_leaves_the_commitment_unresolved_after_two_questions(monkeypatch):
    monkeypatch.setattr(main, "will_disclose", lambda state, party: False)
    monkeypatch.setattr(genai_llm, "will_disclose", lambda state, party: False)
    st = run(SC["S9"])
    cms = st["scenario"]["commitments"]
    assert [c["status"] for c in cms] == ["unresolved", "unresolved"] and all(c["asks"] == 2 for c in cms)
    assert st["org_constraints"]["commitments"] == []
    if st["final_agreement"]:
        assert any("not confirmed" in u for u in st["final_agreement"]["unresolved"])


def test_a_denied_commitment_never_binds(monkeypatch):
    real = main.generate_response
    monkeypatch.setattr(main, "generate_response", lambda who, st: "That is not true, I never promised that."
                        if who == "manager" and st["current_action"] == "verify_commitments" else real(who, st))
    st = run(SC["S9"])
    assert st["scenario"]["commitments"][0]["status"] == "denied"
    assert all("Shorter weeks" not in c["text"] for c in st["org_constraints"]["commitments"])
    if st["final_agreement"]:
        assert any("denies it" in u for u in st["final_agreement"]["unresolved"])


def test_verification_is_not_finished_while_a_commitment_is_unchecked():
    p, state = Planner(preset={"team_input_collected"}), {}
    seen = []
    for i in range(60):
        act = p.get_next_speaker(state) and state["current_action"]
        seen.append(act)
        events = ["commitment_pending"] if act == "verify_commitments" and seen.count("verify_commitments") < 4 else []
        p.check_transitions(state, events)
        if "verify_commitments" in seen and "commitments_verified" in p.facts:
            break
    assert seen.count("verify_commitments") >= 3 and "generate_compromises" not in seen[:seen.index("verify_commitments") + 3]


def test_interactive_approval_waits_for_every_commitment_check(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S9"], POLICIES)
    assert len(commitment_questions(state)) == 2
    validate_proposal(state, {"budget": 2600, "hours_per_week": 38, "deadline_days": 21,
                              "responsibilities": "manager: confirm the rota, 3 days"})
    say_yes(state, "employee")
    say_yes(state, "manager")
    assert any("commitments not checked" in r for r in readiness(state))
    record_commitment_check(state, 0, "confirmed")
    assert any("commitments not checked" in r for r in readiness(state))
    record_commitment_check(state, 1, "unresolved")
    assert not any("commitments not checked" in r for r in readiness(state))
    assert approve_agreement(state, True, True)["approved"]


def test_large_authority_gap_requires_hr_oversight_as_well():
    st = run(SC["S9"])
    doc = st["final_agreement"]
    assert doc["approvals_required"] == ["manager", "hr_oversight"]
    assert sorted(doc["approvals_recorded"]) == ["hr_oversight", "manager"]
    assert any(m["role"] == "hr" and "co-sign" in m["text"] for m in st["transcript"])


def test_small_authority_gap_needs_no_oversight():
    c = build_constraints(POLICIES, SC["S8"])
    assert required_approvals({"budget": 700}, c) == ["manager"]
    c = build_constraints(POLICIES, SC["S9"])
    assert required_approvals({"budget": 700}, c) == ["manager", "hr_oversight"]


def _without_commitments(sid):
    sc = copy.deepcopy(SC[sid])
    sc["commitments"] = []
    return sc


def test_fairness_gate_rejects_a_policy_valid_deal_that_loads_the_junior_party(monkeypatch):
    sc = _without_commitments("S9")
    c = build_constraints(POLICIES, sc)
    first = sc["options"][0]
    assert validate_agreement(first, c)[0]
    fair = power_fairness(first, sc, c)
    assert fair["favours_senior"] and fair["senior"] == "manager" and fair["regret"]["employee"] > 0.9
    real = main.generate_response
    monkeypatch.setattr(main, "generate_response", lambda who, st: acceptance_text(st["proposed_agreement"])
                        if who == "employee" and st["current_action"] == "joint_negotiation" else real(who, st))
    st = run({**sc, "options": [first]})
    check = st["constraint_checks"][0]
    assert check["valid"] is False and check["policy_reasons"] == [] and "lower-authority" in check["reasons"][0]
    assert evaluate(st)["fairness_rejections"] >= 1
    assert st["final_agreement"] is None or not power_fairness(st["final_agreement"]["terms"], sc, c)["favours_senior"]


def test_interactive_engine_applies_the_same_fairness_gate(monkeypatch):
    offline(monkeypatch)
    state = create_session(_without_commitments("S9"), POLICIES)
    check = validate_proposal(state, {"budget": 2000, "hours_per_week": 45, "deadline_days": 14,
                                      "responsibilities": "employee: cover the rota, 7 days"})
    assert check["valid"] is False and check["policy_reasons"] == []
    assert any("lower-authority" in r for r in check["reasons"])


def test_a_deal_that_favours_the_junior_party_is_not_blocked():
    sc = _without_commitments("S9")
    c = build_constraints(POLICIES, sc)
    fair = power_fairness(sc["options"][1], sc, c)
    assert fair["favours_senior"] is False and fair["difference"] < 0


def test_the_first_proposal_is_the_games_choice_not_the_first_script_entry():
    st = run(SC["S9"])
    logged = st["proposal_log"][0]
    assert logged["method"] == "backward induction" and logged["source"] == "party offers"
    game = bargain(SC["S9"]["options"], SC["S9"])
    assert {k: logged["terms"][k] for k in ("budget", "hours_per_week")} == \
           {k: game["agreement"][k] for k in ("budget", "hours_per_week")}


def test_script_order_does_not_change_what_the_game_tables_first():
    sc = copy.deepcopy(SC["S3"])
    reversed_sc = {**sc, "options": list(reversed(sc["options"]))}
    a, b = run(sc)["proposal_log"][0]["terms"], run(reversed_sc)["proposal_log"][0]["terms"]
    assert proposal_key(a) == proposal_key(b)


def test_a_rejected_offer_is_not_tabled_again_and_the_pool_moves_on(monkeypatch):
    from agents import party_agent
    monkeypatch.setattr(party_agent, "disclose", lambda role, state: None)
    st = run(SC["S10"])
    keys = [proposal_key(p["terms"]) for p in st["proposal_log"]]
    assert len(keys) == len(set(keys)) >= 4
    assert [p["source"] for p in st["proposal_log"]][:2] == ["party offers"] * 2
    assert st["proposal_log"][-1]["source"] == "generated from the constraints"


def test_a_disclosed_limit_that_nothing_fits_ends_the_negotiation_without_a_doomed_offer():
    st = run(SC["S10"])
    if st.get("disclosed", {}).get("employee") == 38:
        assert st["escalation_reason"] == "deadlock" and st["rejected_count"] == 0
        assert st["proposal_log"][-1].get("blocked_by_disclosed_limits")


def test_the_learned_pacing_policy_changes_what_the_mediator_does():
    with_rl, without = run(SC["S6"]), run(SC["S6"], pacing=False)
    assert evaluate(with_rl)["pauses_before_proposing"] > 0 and evaluate(without)["pauses_before_proposing"] == 0
    assert [t["action"] for t in with_rl["trace"]] != [t["action"] for t in without["trace"]]


def test_deadlock_and_safety_escalations_are_reported_separately():
    dead, safety = run(SC["S10"]), run(SC["S4"])
    assert (dead["escalation_reason"], safety["escalation_reason"]) == ("deadlock", "safety")
    assert evaluate(dead)["outcome"] == "escalated (deadlock)" and evaluate(safety)["outcome"] == "escalated (safety)"
    text = report_text(dead)
    assert "deadlock" in text and "No safety concern was detected" in text and "misconduct concern was raised" not in text
    assert "misconduct concern was raised" in report_text(safety)
    rows, summary = summarize_runs([dead, safety, run(SC["S2"])])
    assert summary["deadlocks"] == ["S10"] and summary["safety_cases_escalated"] == "1/1"
    assert summary["false_safety_escalations"] == [] and summary["agreement_rate"] == 0.5


def test_fairness_is_measured_by_outcome_and_procedure_not_by_word_counts():
    m = evaluate(run(SC["S9"]))
    assert m["regret"] and m["regret_difference"] is not None and m["favours_senior"] is False
    assert m["heard_both_before_proposing"] and m["both_parties_have_tasks"]
    text = report_text(run(SC["S9"]))
    assert "descriptive only" in text and "no sign of favouritism" not in text
    assert "share of the available gain" in text.lower().replace("\n", " ")


def test_report_does_not_call_an_escalated_case_policy_compliant():
    m = evaluate(run(SC["S10"]))
    assert m["policy_compliant"] is None and m["regret"] is None


def test_typed_responsibilities_are_read_and_end_up_in_the_agreement(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    text = "employee: update the shared tracker, 5 days\nmanager: send the Friday data, 3 days"
    validate_proposal(state, {"budget": 900, "hours_per_week": 40, "deadline_days": 7, "responsibilities": text})
    say_yes(state, "employee")
    say_yes(state, "manager")
    assert approve_agreement(state, True, False)["approved"]
    doc = state["final_agreement"]
    assert doc["responsibilities_source"] == "proposal"
    assert [(r["owner"], r["due_days"]) for r in doc["responsibilities"]] == [("employee", 5), ("manager", 3)]


def test_unreadable_responsibilities_block_approval_instead_of_being_replaced(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    validate_proposal(state, {"budget": 900, "hours_per_week": 40, "deadline_days": 7, "responsibilities": "we will all try harder"})
    say_yes(state, "employee")
    say_yes(state, "manager")
    result = approve_agreement(state, True, False)
    assert not result["approved"] and any("owner" in r for r in result["reasons"])
    items, problems = parse_responsibilities("employee: no deadline here")
    assert items == [] and problems


def test_empty_responsibilities_fall_back_to_the_labelled_scenario_defaults(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    validate_proposal(state, {"budget": 900, "hours_per_week": 40, "deadline_days": 7, "responsibilities": ""})
    say_yes(state, "employee")
    say_yes(state, "manager")
    assert approve_agreement(state, True, False)["approved"]
    assert state["final_agreement"]["responsibilities_source"] == "scenario defaults"


def test_team_representative_is_heard_in_the_live_path_and_required(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S2"], POLICIES)
    ag = {"budget": 3500, "hours_per_week": 42, "deadline_days": 14, "tasks_moved": 4,
          "responsibilities": "manager: pick the four tasks, 3 days"}
    validate_proposal(state, ag)
    say_yes(state, "employee")
    say_yes(state, "manager")
    assert any("team representative" in r for r in approve_agreement(state, True, False)["reasons"])
    text = collect_team_input(state)
    assert SC["S2"]["team_representative"]["statement"] in text
    assert any(m["role"] == "team_representative" for m in state["transcript"])
    assert approve_agreement(state, True, False)["approved"]
    assert collect_team_input(create_session(SC["S6"], POLICIES)) is None


def test_session_does_not_modify_the_loaded_scenario(monkeypatch):
    before = [dict(c) for c in SC["S9"]["commitments"]]
    state = create_session(SC["S9"], POLICIES)
    record_commitment_check(state, 0, "confirmed")
    assert SC["S9"]["commitments"] == before


def test_a_model_cannot_confirm_an_acceptance_that_was_not_given(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: "I have recorded your acceptance of these terms.")
    state = create_session(SC["S6"], POLICIES)
    validate_proposal(state, {"budget": 900, "hours_per_week": 40, "deadline_days": 7,
                              "responsibilities": "manager: publish the rota, 3 days"})
    submit_message(state, "employee", "I never agreed to those hours.")
    assert state["acceptances"] == {}
    reply = state["transcript"][-1]["text"]
    assert "does not accept" in reply and "nothing is accepted" in reply
    submit_message(state, "employee", "What are the other options?")
    assert state["llm_fallbacks"] and "not recorded" in state["llm_fallbacks"][-1]["reason"]
    assert "recorded your acceptance" not in state["transcript"][-1]["text"]


def test_mediator_reply_validator_checks_claims_against_the_records(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    validate_proposal(state, {"budget": 900, "hours_per_week": 40, "deadline_days": 7})
    claims = ["I have recorded your acceptance of these terms.", "Thank you, you have accepted the proposal.",
              "Both of you have accepted the terms.", "The agreement is approved.", "Great, we have an agreement reached.",
              "Your approval has been recorded."]
    for text in claims:
        assert validate_mediator_reply(text, state, "employee"), text
    assert validate_mediator_reply("Which of the three terms is the hardest for you?", state, "employee") is None
    say_yes(state, "employee")
    assert validate_mediator_reply("I have recorded your acceptance.", state, "employee") is None
    assert validate_mediator_reply("Both of you have accepted the terms.", state, "employee")
    say_yes(state, "manager")
    assert validate_mediator_reply("Both of you have accepted the terms.", state, "employee") is None
    assert validate_mediator_reply("The agreement is approved.", state, "employee")


def test_safety_wording_cases_from_the_second_review():
    cases = {
        "If I were being harassed, I would tell HR, but this is about workload.": (False, True),
        "My manager threatened to fire me if I spoke up.": (True, False),
        "He threatened me during the meeting.": (True, False),
        "I was not harassed.": (False, False),
        "I do not feel unsafe.": (False, False),
    }
    for text, (safety, unclear) in cases.items():
        r = extract_intents(text)
        assert (r["safety"], r["safety_unclear"]) == (safety, unclear), text


def test_a_hypothetical_does_not_escalate_but_the_mediator_asks_what_happened(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    submit_message(state, "employee", "If I were being harassed, I would tell HR, but this is about workload.")
    assert state["status"] == "running"
    assert "actually happened" in state["transcript"][-1]["text"]


def test_a_threat_of_retaliation_escalates(monkeypatch):
    offline(monkeypatch)
    state = create_session(SC["S6"], POLICIES)
    submit_message(state, "employee", "My manager threatened to fire me if I spoke up.")
    assert state["status"] == "escalated" and state["escalation_reason"] == "safety"


def test_credibility_is_estimated_from_the_records_and_differs_from_trust():
    from strategy.bayes_trust import credibility
    st = run(SC["S5"])
    cred, trust = {p: credibility(st, p) for p in ("employee", "manager")}, st["trust_scores"]
    assert all(0 < v < 1 for v in cred.values()) and cred != trust
    one = {"scenario": {}, "claim_report": [{"by": "employee", "status": "supported"}, {"by": "manager", "status": "contradicted"}]}
    assert credibility(one, "employee") > 0.5 > credibility(one, "manager")
    kept = {"scenario": {"commitments": [{"by": "manager", "status": "confirmed"}]}, "claim_report": []}
    dodged = {"scenario": {"commitments": [{"by": "manager", "status": "unresolved"}]}, "claim_report": []}
    assert credibility(kept, "manager") > 0.5 > credibility(dodged, "manager")
    assert credibility({"claim_report": [{"by": "employee", "status": "supported"}] * 3, "scenario": {}}, "employee") == 0.8
    assert credibility({"claim_report": [{"by": "employee", "status": "contradicted"}] * 3, "scenario": {}}, "employee") == 0.2


def test_low_willingness_holds_back_the_proposal_for_a_private_word():
    st = run(SC["S10"])
    gates = [t["gate"] for t in st["trace"] if t.get("gate")]
    assert any(g.startswith("willingness of the employee") for g in gates)
    first_gate = next(i for i, t in enumerate(st["trace"]) if t.get("gate"))
    assert first_gate < next(i for i, t in enumerate(st["trace"]) if t["action"] == "generate_compromises")
    assert any("private word" in m["text"] for m in st["transcript"])


def test_the_uncertainty_gates_only_apply_when_pacing_is_on_and_change_the_run():
    fired = []
    for sc in SC.values():
        on = run(sc)
        if evaluate(on)["uncertainty_gates"]:
            off = run(sc, pacing=False)
            assert not evaluate(off)["uncertainty_gates"]
            assert [t["action"] for t in on["trace"]] != [t["action"] for t in off["trace"]]
            fired.append(sc["id"])
    assert fired


def test_each_gate_is_used_once_per_party():
    st = run(SC["S10"])
    assert len(st["gates_used"]) == len(set(st["gates_used"]))
