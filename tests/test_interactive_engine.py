import json
from pathlib import Path

from agents.genai_llm import acceptance_text
from interactive_engine import (approve_agreement, create_session, record_commitment_check, submit_message,
                                suggest_agreement, validate_proposal)
from logic.game_theory import choose_proposal


def say_yes(state, role):
    submit_message(state, role, acceptance_text(state["proposed_agreement"]))

BASE = Path(__file__).resolve().parents[1]
SCENARIOS = json.loads((BASE / "data/scenarios.json").read_text(encoding="utf-8"))
POLICIES = json.loads((BASE / "data/org_policies.json").read_text(encoding="utf-8"))


def test_interactive_message_is_retained_and_mediator_responds(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)
    state = create_session(SCENARIOS[0], POLICIES)
    submit_message(state, "employee", "I need clearer responsibilities and a shared tracker.")
    assert state["transcript"][-2]["role"] == "employee"
    assert state["transcript"][-1]["role"] == "mediator"
    assert state["turn"] == 1


def test_safety_concern_escalates_and_prevents_agreement(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)
    state = create_session(SCENARIOS[0], POLICIES)
    submit_message(state, "employee", "I feel unsafe and have been harassed.")
    assert state["status"] == "escalated"
    state["proposed_agreement"] = {"budget": 3000, "hours_per_week": 40, "deadline_days": 7}
    result = approve_agreement(state, True, True)
    assert not result["approved"]


def test_csp_rejects_invalid_and_accepts_valid_proposal():
    state = create_session(SCENARIOS[0], POLICIES)
    bad = validate_proposal(state, {"budget": 6000, "hours_per_week": 50, "deadline_days": 1})
    assert not bad["valid"]
    good = validate_proposal(state, {"budget": 3500, "hours_per_week": 40, "deadline_days": 7, "responsibilities": "tracker"})
    assert good["valid"]


def test_minimax_returns_feasible_candidate():
    sc = SCENARIOS[0]
    constraints = {"max_budget": POLICIES["max_budget"], "max_hours": POLICIES["max_hours_per_week"],
                   "min_deadline_days": POLICIES["min_deadline_days"]}
    proposal = choose_proposal(sc["options"], sc, constraints)
    assert proposal is not None
    assert proposal["budget"] <= constraints["max_budget"]
    assert proposal["hours_per_week"] <= constraints["max_hours"]
    assert proposal["deadline_days"] >= constraints["min_deadline_days"]


def test_manager_and_hr_approval_gates(monkeypatch):
    monkeypatch.setattr("interactive_engine.complete", lambda *a, **k: None)
    state = create_session(SCENARIOS[0], POLICIES)
    state["proposed_agreement"] = {"budget": 4500, "hours_per_week": 40, "deadline_days": 7,
                                   "responsibilities": "employee: keep the tracker updated, 7 days"}
    record_commitment_check(state, 0, "confirmed")
    say_yes(state, "employee")
    say_yes(state, "manager")
    assert not approve_agreement(state, False, False)["approved"]
    assert not approve_agreement(state, True, False)["approved"]
    assert approve_agreement(state, True, True)["approved"]
    assert state["approvals"] == ["manager", "hr_finance"]
