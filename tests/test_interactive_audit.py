import json
from pathlib import Path

from agents.genai_llm import acceptance_text
from interactive_engine import (approve_agreement, commitment_questions, create_session, escalation_message,
                                record_commitment_check, submit_message, suggest_agreement, validate_proposal)
from strategy.audit import audit_interactive

BASE = Path(__file__).resolve().parents[1]
SCENARIOS = json.loads((BASE / "data/scenarios.json").read_text(encoding="utf-8"))
POLICIES = json.loads((BASE / "data/org_policies.json").read_text(encoding="utf-8"))


def _ready_session(monkeypatch, idx=0):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)
    state = create_session(SCENARIOS[idx], POLICIES)
    for i, _ in commitment_questions(state):
        record_commitment_check(state, i, "unresolved")
    ag = suggest_agreement(state)
    validate_proposal(state, ag)
    for role in ("employee", "manager"):
        submit_message(state, role, acceptance_text(state["proposed_agreement"]))
    return state


def test_clean_agreement_runs_audit_and_is_documented(monkeypatch):
    state = _ready_session(monkeypatch)
    res = approve_agreement(state, True, True)
    assert res["approved"], res
    assert state["audit"]["passed"] and state["final_agreement"]
    assert any(m.get("action") == "evaluator_audit" for m in state["transcript"])


def test_blocking_audit_prevents_documentation_and_escalates_with_audit(monkeypatch):
    state = _ready_session(monkeypatch)
    fake = {"passed": False, "findings": [], "warnings": [],
            "blocking": [{"check": "evidence", "severity": "block", "detail": "an evidence statement is ungrounded"}], "checks": {}}
    monkeypatch.setattr("interactive_engine.audit_interactive", lambda *a, **k: fake)
    res = approve_agreement(state, True, True)
    assert not res["approved"] and res["escalated"]
    assert state["status"] == "escalated" and state["escalation_reason"] == "audit"
    assert state["final_agreement"] is None
    assert "evaluator" in escalation_message(state)


def test_audit_warnings_are_kept_and_returned(monkeypatch):
    state = _ready_session(monkeypatch)
    warn = {"check": "parity", "severity": "warn", "detail": "tone differed"}
    real = audit_interactive
    def with_warning(*a, **k):
        r = real(*a, **k)
        r["findings"].append(warn); r["warnings"].append(warn)
        return r
    monkeypatch.setattr("interactive_engine.audit_interactive", with_warning)
    res = approve_agreement(state, True, True)
    assert res["approved"] and warn in res["warnings"] and warn in state["audit_warnings"]


def test_terms_changed_after_validation_are_caught_by_the_audit(monkeypatch):
    state = _ready_session(monkeypatch)
    ag = dict(state["proposed_agreement"])
    state["constraint_checks"][-1]["agreement"] = {**ag, "budget": ag["budget"] + 100}
    res = audit_interactive(state, ag)
    assert not res["passed"] and any(f["check"] == "integrity" for f in res["blocking"])


def test_audit_skips_missing_fields_instead_of_crashing():
    state = create_session(SCENARIOS[0], POLICIES)
    res = audit_interactive(state, {"budget": 3500, "hours_per_week": 40, "deadline_days": 7})
    assert isinstance(res["findings"], list)


def test_escalation_messages_do_not_call_deadlock_a_safety_incident():
    base = {"escalation_reason": None}
    msgs = {r: escalation_message({"escalation_reason": r}) for r in ("safety", "deadlock", "audit", "policy", None, "weird")}
    assert len(set(msgs.values())) == 5 and msgs[None] == msgs["weird"]
    for r in ("deadlock", "audit", "policy", None):
        assert "safety or misconduct" not in msgs[r]
    assert "no feasible agreement" in msgs["deadlock"].lower()
    assert "human/HR" in msgs["safety"]
