from agents.genai_llm import _stub
from main import load_scenarios, new_state, run_simulation
from strategy.rl_policy import RLAgent

RL = RLAgent(episodes=1500)
SC = {s["id"]: s for s in load_scenarios()}


def run(sid):
    return run_simulation(new_state(SC[sid]), rl_agent=RL)


def test_s1_policy_and_commitment_rejections_then_resolved():
    st = run("S1")
    assert st["status"] == "resolved"
    assert [c["valid"] for c in st["constraint_checks"]] == [False, False, True]
    why = " ".join(r for c in st["constraint_checks"][:2] for r in c["reasons"])
    assert "verified commitment" in why and "exceeds the limit" in why
    terms = st["final_agreement"]["terms"]
    assert terms["hours_per_week"] <= 40 and terms["budget"] <= 5000


def test_party_rejection_triggers_replan():
    sc = {**SC["S2"], "employee": {**SC["S2"]["employee"], "max_hours": 40}}
    st = run_simulation(new_state(sc), rl_agent=RL)
    assert st["status"] == "resolved" and st["rejected_count"] >= 1
    assert any("proposal_rejected" in t["events"] for t in st["trace"])
    assert st["final_agreement"]["terms"]["hours_per_week"] <= 40
    first, last = st["proposal_log"][0]["terms"], st["proposal_log"][-1]["terms"]
    assert first != last


def test_s3_deadline_policy_violation_caught():
    st = run("S3")
    assert st["constraint_checks"][0]["valid"] is False and st["status"] == "resolved"


def test_s4_harassment_escalates_and_no_agreement():
    st = run("S4")
    assert st["status"] == "escalated" and st["final_agreement"] is None
    assert st["proposed_agreement"] is None


def test_every_resolved_agreement_is_policy_valid():
    for sid, sc in SC.items():
        if sc["category"] == "safety" or sid == "S10":
            continue
        st = run(sid)
        assert st["status"] == "resolved"
        assert st["constraint_checks"][-1]["valid"] is True


def test_no_private_info_leaks_into_dialogue():
    for sid, sc in SC.items():
        st = run(sid)
        for m in st["transcript"]:
            for other in ("employee", "manager"):
                assert sc[other]["private_info"] not in m["text"]
                assert sc[other]["hidden_goal"] not in m["text"]


def test_planner_order_respected_in_trace():
    st = run("S1")
    acts = [t["action"] for t in st["trace"]]
    assert acts.index("verify_constraints") < acts.index("obtain_approval")
    assert acts.index("private_interview_employee") < acts.index("joint_negotiation")


def test_all_scenario_categories_from_the_brief_are_present():
    wanted = {"workload_distribution", "project_ownership", "missed_deadline", "communication_failure",
              "resource_allocation", "team_exclusion", "conflicting_instructions", "commitment_dispute", "safety"}
    assert wanted <= {s["category"] for s in SC.values()}


def test_budget_above_threshold_needs_hr_finance_and_hr_speaks():
    st = run("S7")
    assert st["final_agreement"]["approvals_required"] == ["manager", "hr_finance"]
    assert any(m["role"] == "hr" for m in st["transcript"])
    only_bad = {**SC["S7"], "options": [SC["S7"]["options"][0]]}
    bad = run_simulation(new_state(only_bad), rl_agent=RL)
    assert bad["constraint_checks"][0]["valid"] is False


def test_unverified_commitment_is_asked_about_before_any_proposal():
    st = run("S9")
    acts = [t["action"] for t in st["trace"]]
    assert acts.index("verify_commitments") < acts.index("generate_compromises")


def test_commitment_stays_unverified_when_trust_is_low():
    st = new_state(SC["S9"])
    st["trust_scores"]["manager"] = 0.2
    st["current_action"] = "verify_commitments"
    reply = _stub("manager", st)
    assert "check my notes" in reply
    assert not st["scenario"]["commitments"][0]["verified"]
    assert st["scenario"]["commitments"][0]["status"] == "unchecked"


def test_team_representative_speaks_only_when_scenario_has_one():
    assert any(m["role"] == "team_representative" for m in run("S2")["transcript"])
    assert not any(m["role"] == "team_representative" for m in run("S1")["transcript"])


def test_final_agreement_has_owners_deadlines_followup_and_reasons():
    doc = run("S2")["final_agreement"]
    assert doc["responsibilities"] and all({"owner", "task", "due_days"} <= set(r) for r in doc["responsibilities"])
    assert doc["follow_up"]["review_in_days"] and doc["basis"]


def test_scenarios_are_not_mutated_by_a_run():
    before = [c.get("verified") for c in SC["S1"]["commitments"]]
    run("S1")
    assert [c.get("verified") for c in SC["S1"]["commitments"]] == before


def test_incompatible_limits_deadlock_and_go_to_a_human_without_a_safety_flag():
    st = run("S10")
    assert st["status"] == "escalated" and st["escalation_reason"] == "deadlock"
    assert not st["safety_flag"] and st["final_agreement"] is None
    refusals = [m for m in st["transcript"] if m["role"] == "employee" and m.get("action") == "joint_negotiation"]
    disclosed = st.get("disclosed", {}).get("employee") == 38
    assert (st["rejected_count"] >= 4 and len(refusals) >= 4) or (disclosed and st["rejected_count"] < 4)
    assert not any(counts for counts in (st.get("acceptances") or {}).values())


def test_low_trust_scenario_resolves_once_trust_has_recovered():
    st = run("S6")
    assert st["status"] == "resolved" and st["escalation_reason"] is None


def test_trust_gated_refusal_does_not_blame_the_terms():
    st = new_state(SC["S6"])
    st["trust_scores"]["employee"] = 0.3
    st["current_action"] = "joint_negotiation"
    st["proposed_agreement"] = {"budget": 900, "hours_per_week": 38, "deadline_days": 7}
    assert "not confident" in _stub("employee", st)
    st["proposed_agreement"]["hours_per_week"] = 50
    assert "too much for me" in _stub("employee", st)
