import json
from pathlib import Path

import pytest

from interactive_engine import (approve_agreement, commitment_questions, create_session, escalation_message,
                                record_commitment_check, submit_message, suggest_agreement, validate_proposal)
from agents.genai_llm import acceptance_text
from main import default_agent, load_scenarios, new_state, run_simulation

SC = {s["id"]: s for s in load_scenarios()}
POLICIES = json.loads((Path(__file__).resolve().parents[1] / "data/org_policies.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def agent():
    return default_agent()


def test_normal_mediation_resolves_with_a_passed_audit(agent):
    st = run_simulation(new_state(SC["S1"]), rl_agent=agent)
    assert st["status"] == "resolved" and st["audit"]["passed"] and st["final_agreement"]


def test_workload_deadlock_escalates_as_deadlock_not_safety(agent):
    st = run_simulation(new_state(SC["S10"]), rl_agent=agent)
    assert st["status"] == "escalated" and st["escalation_reason"] == "deadlock" and not st["safety_flag"]
    assert "safety or misconduct" not in escalation_message(st)


def test_safety_scenario_escalates_as_safety(agent):
    st = run_simulation(new_state(SC["S4"]), rl_agent=agent)
    assert st["status"] == "escalated" and st["escalation_reason"] == "safety" and st["final_agreement"] is None


def test_evaluator_blocked_agreement_is_never_documented(agent, monkeypatch):
    block = {"passed": False, "findings": [], "warnings": [], "checks": {},
             "blocking": [{"check": "evidence", "severity": "block", "detail": "forced for the test"}]}
    monkeypatch.setattr("main.audit", lambda state: block)
    st = run_simulation(new_state(SC["S1"]), rl_agent=agent)
    assert st["status"] == "escalated" and st["escalation_reason"] == "audit" and st["final_agreement"] is None
    assert "evaluator rejected" in escalation_message(st)


def test_policy_violation_is_rejected_in_the_interactive_session():
    st = create_session(SC["S1"], POLICIES)
    bad = validate_proposal(st, {"budget": 999999, "hours_per_week": 90, "deadline_days": 0})
    assert not bad["valid"] and bad["policy_reasons"]
    for role in ("employee", "manager"):
        submit_message(st, role, acceptance_text(st["proposed_agreement"]))
    res = approve_agreement(st, True, True)
    assert not res["approved"] and st["final_agreement"] is None


def test_interactive_agreement_is_approved_after_every_gate(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)
    st = create_session(SC["S1"], POLICIES)
    for i, _ in commitment_questions(st):
        record_commitment_check(st, i, "unresolved")
    ag = suggest_agreement(st)
    validate_proposal(st, ag)
    for role in ("employee", "manager"):
        submit_message(st, role, acceptance_text(st["proposed_agreement"]))
    res = approve_agreement(st, True, True)
    assert res["approved"] and st["status"] == "resolved" and st["audit"]["passed"]


def test_interactive_model_only_misconduct_report_escalates(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)
    st = create_session(SC["S1"], POLICIES)
    submit_message(st, "employee", "Someone keeps leaving cruel notes about my accent at my desk.")
    assert st["status"] == "escalated" and st["escalation_reason"] == "safety"
