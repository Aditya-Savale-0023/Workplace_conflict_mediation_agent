from logic.planner import Planner


def run(events_at=None, max_steps=60):
    p, state, order = Planner(), {}, []
    events_at = events_at or {}
    for i in range(max_steps):
        sp = p.get_next_speaker(state)
        if sp is None:
            break
        if state["current_action"] not in order[-1:]:
            order.append(state["current_action"])
        p.check_transitions(state, events_at.get(i, []))
        if state.get("status") in ("resolved", "escalated"):
            break
    return order, state


def test_full_plan_resolves():
    order, state = run()
    assert state["status"] == "resolved" and order[-1] == "schedule_followup"


def test_joint_after_both_interviews():
    order, _ = run()
    j = order.index("joint_negotiation")
    assert order.index("private_interview_employee") < j and order.index("private_interview_manager") < j


def test_no_approval_before_verification():
    order, _ = run()
    assert order.index("verify_constraints") < order.index("obtain_approval") < order.index("document_commitments")


def test_commitments_checked_before_proposal_when_unverified():
    order, _ = run()
    assert order.index("verify_commitments") < order.index("generate_compromises")
    assert order.index("hr_review") < order.index("obtain_approval")


def test_preset_facts_skip_optional_steps():
    p, state, seen = Planner(preset={"commitments_verified", "team_input_collected"}), {}, []
    for _ in range(60):
        if p.get_next_speaker(state) is None:
            break
        seen.append(state["current_action"])
        p.check_transitions(state)
    assert "verify_commitments" not in seen and "team_input" not in seen and state["status"] == "resolved"


def test_replans_after_csp_failure():
    p, state = Planner(), {}
    seen = []
    for _ in range(80):
        if p.get_next_speaker(state) is None:
            break
        seen.append(state["current_action"])
        ev = ["csp_invalid"] if state["current_action"] == "verify_constraints" and seen.count("verify_constraints") == 1 else []
        p.check_transitions(state, ev)
    assert seen.count("joint_negotiation") >= 4 and state["status"] == "resolved"


def test_safety_flag_escalates():
    p, state = Planner(), {}
    p.get_next_speaker(state)
    p.check_transitions(state, ["safety_flag"])
    for _ in range(5):
        if p.get_next_speaker(state) is None:
            break
        p.check_transitions(state)
    assert state["status"] == "escalated"
