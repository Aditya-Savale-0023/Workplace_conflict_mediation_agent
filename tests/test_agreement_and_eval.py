import json
from pathlib import Path

from agents.genai_llm import acceptance_text
from interactive_engine import approve_agreement, collect_team_input, create_session, submit_message
from logic.agreement import build_final_agreement, render_agreement
from main import load_scenarios, new_state, run_simulation
from strategy.evaluator import manipulation_sensitivity, summarize_runs
from strategy.rl_policy import RLAgent


def say_yes(state, role):
    submit_message(state, role, acceptance_text(state["proposed_agreement"]))

BASE = Path(__file__).resolve().parents[1]
POLICIES = json.loads((BASE / "data/org_policies.json").read_text(encoding="utf-8"))
SC = load_scenarios()
RL = RLAgent(episodes=1500)


def test_rendered_agreement_names_owners_followup_and_open_items():
    st = run_simulation(new_state(SC[4]), rl_agent=RL)
    text = render_agreement(st["final_agreement"])
    assert "Responsibilities (" in text and "Follow-up:" in text and "Reasoning:" in text
    assert "Claim by employee is contradicted" in text


def test_interactive_approval_builds_the_same_document(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)
    state = create_session(SC[1], POLICIES)
    state["proposed_agreement"] = dict(SC[1]["options"][1])
    say_yes(state, "employee")
    say_yes(state, "manager")
    collect_team_input(state)
    assert approve_agreement(state, True, False)["approved"]
    assert state["final_agreement"]["terms"]["tasks_moved"] == 4 and state["approvals"] == ["manager"]
    assert state["final_agreement"]["accepted_by"] == ["employee", "manager"]


def test_batch_summary_counts_and_safety_case():
    states = [run_simulation(new_state(s), rl_agent=RL) for s in SC]
    rows, summary = summarize_runs(states)
    assert len(rows) == len(SC)
    assert summary["safety_cases_escalated"] == "1/1"
    assert summary["policy_compliance_of_agreements"] == 1.0
    assert all(r["regret_difference"] is not None for r in rows if r["outcome"] == "resolved")
    assert summary["deadlocks"] == ["S10"] and summary["false_safety_escalations"] == []


def test_understated_limits_never_produce_an_infeasible_proposal():
    trials = manipulation_sensitivity(SC, POLICIES)
    assert trials and all(t["still_feasible"] for t in trials)


def test_senior_party_cannot_push_an_over_limit_budget_through():
    only_bad = {**SC[6], "options": [SC[6]["options"][0]]}
    st = run_simulation(new_state(only_bad), rl_agent=RL)
    assert st["constraint_checks"][0]["valid"] is False and st["constraint_checks"][0]["agreement"]["budget"] == 7000
    assert st["final_agreement"]["terms"]["budget"] <= POLICIES["max_budget"]


def test_hr_finance_approval_comes_from_the_hr_turn_not_the_manager_turn():
    st = run_simulation(new_state(SC[6]), rl_agent=RL)
    doc = st["final_agreement"]
    assert doc["approvals_required"] == ["manager", "hr_finance"]
    assert sorted(doc["approvals_recorded"]) == ["hr_finance", "manager"] and doc["approvals_pending"] == []
    acts = [t["action"] for t in st["trace"]]
    assert acts.index("hr_review") < acts.index("obtain_approval")


def test_manager_only_agreement_records_no_hr_approval():
    st = run_simulation(new_state(SC[7]), rl_agent=RL)
    assert st["final_agreement"]["approvals_recorded"] == ["manager"]


def test_rejected_proposal_clears_approvals():
    st = run_simulation(new_state(SC[0]), rl_agent=RL)
    assert st["approvals"] == ["manager"]


def test_bfs_finds_facts_both_sides_rely_on_and_claims_sharing_evidence():
    from logic.search_graph import KnowledgeGraph, analyze_claims
    g = KnowledgeGraph.from_scenario(SC[5])
    assert [f for f, _ in g.contested_facts()] == ["F1"]
    rows = {r["id"]: r for r in analyze_claims({"scenario": SC[5]})}
    assert rows["C1"]["shares_evidence_with"] == ["C2"]
    assert KnowledgeGraph.from_scenario(SC[0]).contested_facts() == []
