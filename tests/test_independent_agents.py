import copy
import json
import re
from pathlib import Path

import main
from agents import deliberation, genai_llm, objectives, party_agent, views
from agents.role_agents import HRAgent, TeamRepAgent, team_statement

SC = {s["id"]: s for s in main.load_scenarios()}


def state_for(sid, **over):
    st = main.new_state(SC[sid])
    st.update(over)
    return st


def _propose(st, **terms):
    st["proposed_agreement"] = {"budget": 1500, "hours_per_week": 40, "deadline_days": 10, "tasks_moved": 0, **terms}
    return st


def test_views_never_contain_another_roles_private_fields():
    for sid, sc in SC.items():
        st = state_for(sid)
        st["transcript"] = [{"role": "employee", "text": sc["employee"]["complaint"], "action": "private_interview_employee"},
                            {"role": "manager", "text": sc["manager"]["complaint"], "action": "private_interview_manager"}]
        for role in ("employee", "manager", "team_representative", "hr"):
            blob = json.dumps(views.view_for(role, st), default=str)
            for owner in views.PARTIES:
                if owner == role:
                    continue
                for secret in views.private_text_of(owner, st):
                    assert secret not in blob, (sid, role, owner, secret)


def test_limits_appear_only_in_the_owners_own_view():
    for sid, sc in SC.items():
        st = state_for(sid)
        e, m = views.view_for("employee", st), views.view_for("manager", st)
        assert "max_hours" in e["me"] and "max_budget" not in e["other"] and "max_hours" not in e["other"]
        assert "max_budget" in m["me"] and "max_hours" not in m["other"] and "max_budget" not in m["other"]
        for role in ("team_representative", "hr"):
            v = views.view_for(role, st)
            assert not any(k in v.get("me", {}) for k in ("max_hours", "max_budget"))


def test_team_and_hr_see_no_party_private_data_at_all():
    st = state_for("S2")
    for role in ("team_representative", "hr"):
        blob = json.dumps(views.view_for(role, st), default=str)
        for owner in views.PARTIES:
            for secret in views.private_text_of(owner, st):
                assert secret not in blob
        assert "trust" not in views.view_for(role, st)


def test_a_party_learns_the_others_limit_only_when_it_was_disclosed():
    st = state_for("S2")
    assert "max_budget" not in views.view_for("employee", st)["other"]
    st["disclosed"]["manager"] = 4000
    assert views.view_for("employee", st)["other"]["max_budget"] == 4000


def test_private_word_is_not_in_the_other_partys_transcript():
    st = state_for("S2")
    st["transcript"] = [{"role": "mediator", "text": "hello", "action": "present_summary"},
                        {"role": "manager", "text": "my ceiling is 4000", "action": "pacing"}]
    texts = [m["text"] for m in views.view_for("employee", st)["transcript"]]
    assert "hello" in texts and "my ceiling is 4000" not in texts


def test_the_audit_does_not_import_the_role_agents():
    src = Path(main.BASE / "strategy" / "audit.py").read_text(encoding="utf-8")
    for name in ("role_agents", "party_agent", "objectives", "deliberation", "genai_llm", "views"):
        assert not re.search(rf"(from|import) .*\b{name}\b", src), name


def test_roles_weigh_different_things():
    sc = SC["S1"]
    assert set(objectives.weights("employee", sc)) != set(objectives.weights("manager", sc))
    assert set(objectives.weights("hr", sc)).isdisjoint(set(objectives.weights("employee", sc)) - {"fair_share"})


def test_weights_depend_on_the_case():
    assert objectives.weights("employee", SC["S8"])["voice"] > objectives.weights("employee", SC["S10"])["voice"]
    assert objectives.weights("manager", SC["S1"])["speed"] > objectives.weights("manager", SC["S7"])["speed"]
    assert objectives.weights("manager", SC["S7"])["cost"] > objectives.weights("manager", SC["S1"])["cost"]


def test_a_scenario_can_override_a_roles_objectives():
    sc = copy.deepcopy(SC["S1"])
    sc["objectives"] = {"employee": {"workload": 1.0}}
    assert objectives.weights("employee", sc) == {"workload": 1.0}


def test_the_same_proposal_scores_differently_for_each_party():
    st = state_for("S1")
    ag = {"budget": 4200, "hours_per_week": 42, "deadline_days": 10, "tasks_moved": 0}
    e = objectives.party_scores("employee", ag, st["scenario"], st["org_constraints"])
    m = objectives.party_scores("manager", ag, st["scenario"], st["org_constraints"])
    assert set(e) != set(m)
    assert objectives.weighted("employee", e, st["scenario"]) != objectives.weighted("manager", m, st["scenario"])


def test_a_party_refuses_for_its_own_objective_and_names_it():
    st = _propose(state_for("S1"), budget=2500, hours_per_week=45, deadline_days=7)
    st["scenario"]["style"] = {"employee": "stubborn"}
    st["trust_scores"] = {"employee": 0.9, "manager": 0.9}
    st["rejected_count"] = 0
    d = party_agent.decide("employee", st)
    assert d["objective"] is not None and d["objective"] < objectives.reservation("employee", "stubborn", 0)
    assert d["kind"] in ("counter", "refuse") and d["weakest"]


def test_reservation_falls_with_every_rejection():
    assert objectives.reservation("employee", "firm", 2) < objectives.reservation("employee", "firm", 0)
    assert objectives.reservation("employee", "stubborn", 0) > objectives.reservation("employee", "flexible", 0)


def test_counter_offer_is_best_for_the_proposer_among_what_the_other_can_live_with():
    st = _propose(state_for("S1"))
    c = party_agent.counter_offer("employee", st)
    assert c and party_agent.within_limit("employee", st["scenario"], c)
    again = party_agent.counter_offer("manager", st)
    assert again and party_agent.within_limit("manager", st["scenario"], again)
    assert c["deadline_days"] <= 14 and again["deadline_days"] <= 14
    assert c["deadline_days"] >= again["deadline_days"]


def test_team_rep_conditions_support_on_its_own_needs():
    st = _propose(state_for("S2"), budget=3000, hours_per_week=42, deadline_days=14, tasks_moved=0)
    r = TeamRepAgent.review(st)
    assert r["stance"] != "support"
    assert any("tasks" in c for c in r["conditions"])
    st = _propose(state_for("S2"), budget=3500, hours_per_week=42, deadline_days=14, tasks_moved=4)
    assert TeamRepAgent.review(st)["stance"] == "support"


def test_team_rep_opposes_what_exceeds_team_capacity():
    st = _propose(state_for("S2"), budget=3500, hours_per_week=42, deadline_days=14, tasks_moved=9)
    assert TeamRepAgent.review(st)["scores"]["relief"] == 0.0


def test_team_statement_matches_the_stance():
    st = _propose(state_for("S2"), tasks_moved=0, deadline_days=14)
    r = TeamRepAgent.review(st)
    text = team_statement(r, SC["S2"]["team_representative"])
    assert ("if you" in text) == (r["stance"] == "conditional")


def test_no_team_rep_means_neutral_review():
    st = _propose(state_for("S1"))
    assert TeamRepAgent.review(st)["stance"] == "support"


def test_hr_policy_compliance_is_a_hard_rule():
    st = _propose(state_for("S1"), budget=9000)
    d = HRAgent.decide(st)
    assert d["approved"] is False and d["kind"] == "reject" and d["reasons"]


def test_hr_can_reject_a_compliant_proposal_on_its_own_objectives(monkeypatch):
    st = _propose(state_for("S2"), budget=3500, hours_per_week=42, deadline_days=14, tasks_moved=4)
    assert HRAgent.decide(st)["approved"] is True
    monkeypatch.setitem(objectives._CFG, "hr_reject_below", 1.01)
    d = HRAgent.decide(st)
    assert d["approved"] is False and "HR is not satisfied" in d["reasons"][0]


def test_hr_decision_keeps_the_old_keys_and_follows_enforce_policy():
    st = _propose(state_for("S1"), budget=9000)
    st["enforce_policy"] = False
    d = genai_llm.hr_decision(st)
    assert d["approved"] is True
    for k in ("needs_finance", "needs_oversight", "required", "hr_labels"):
        assert k in d


def test_hr_weighs_the_team_stance():
    st = _propose(state_for("S2"), budget=3000, hours_per_week=42, deadline_days=14, tasks_moved=0)
    assert HRAgent.decide(st)["scores"]["team_impact"] < 1.0


def _fake_llm(monkeypatch, reply):
    monkeypatch.setattr(deliberation, "_backend_up", lambda: True)
    monkeypatch.setattr(genai_llm, "complete", lambda *a, **k: reply)


def _borderline_state(monkeypatch):
    st = _propose(state_for("S1"), budget=4200, hours_per_week=42, deadline_days=10)
    st["trust_scores"] = {"employee": 0.9, "manager": 0.9}
    obj = party_agent.decide("employee", st)["objective"]
    monkeypatch.setitem(objectives._CFG["reservation_base"], "flexible", obj + 0.02)
    st["decision_cache"] = {}
    return st


def test_a_model_can_decide_inside_the_open_band(monkeypatch):
    st = _borderline_state(monkeypatch)
    default = party_agent.decide("employee", st)
    assert default["source"] == "code"
    st["decision_cache"] = {}
    flip = "accept" if default["kind"] != "accept" else "counter"
    _fake_llm(monkeypatch, json.dumps({"choice": flip, "reason": "I can live with it"}))
    d = party_agent.decide("employee", st)
    assert d["source"] == "model"
    if flip == "accept" or d["counter"]:
        assert d["kind"] == flip
    assert st["decision_log"][-1]["source"] == "model"


def test_the_model_cannot_override_a_limit(monkeypatch):
    st = _propose(state_for("S1"), hours_per_week=60)
    _fake_llm(monkeypatch, json.dumps({"choice": "accept", "reason": "fine"}))
    d = party_agent.decide("employee", st)
    assert d["kind"] == "refuse" and d["reason"] == "limit" and d["source"] == "code"


def test_a_bad_model_answer_leaves_the_codes_choice(monkeypatch):
    st = _borderline_state(monkeypatch)
    default = party_agent.decide("employee", st)["kind"]
    st["decision_cache"] = {}
    _fake_llm(monkeypatch, "I think we should all be friends")
    d = party_agent.decide("employee", st)
    assert d["kind"] == default and d["source"] == "code"
    assert st["llm_fallbacks"][-1]["speaker"] == "employee"


def test_a_decision_is_made_once_per_proposal(monkeypatch):
    st = _borderline_state(monkeypatch)
    st["decision_cache"] = {}
    calls = []
    monkeypatch.setattr(deliberation, "_backend_up", lambda: True)
    monkeypatch.setattr(genai_llm, "complete", lambda *a, **k: calls.append(1) or json.dumps({"choice": "accept", "reason": "ok"}))
    first = party_agent.decide("employee", st)
    second = party_agent.decide("employee", st)
    assert first["kind"] == second["kind"] and len(calls) == 1


def test_the_prompt_contains_only_the_roles_own_view(monkeypatch):
    st = _borderline_state(monkeypatch)
    st["decision_cache"] = {}
    seen = []
    monkeypatch.setattr(deliberation, "_backend_up", lambda: True)
    monkeypatch.setattr(genai_llm, "complete", lambda system, user, **k: seen.append(system + user) or None)
    party_agent.decide("employee", st)
    other = st["scenario"]["manager"]
    assert seen and other["private_info"] not in seen[0] and other["hidden_goal"] not in seen[0]
    assert st["scenario"]["employee"]["private_info"] in seen[0]


def test_team_review_is_spoken_before_hr_and_recorded():
    st = main.run_simulation(main.new_state(SC["S2"]))
    acts = [m.get("action") for m in st["transcript"]]
    assert "team_review" in acts
    assert st["status"] == "resolved"
    assert acts.index("team_review") < len(acts) - 1 and st["team_review"]["stance"] in ("support", "conditional", "oppose")


def test_a_hr_rejection_changes_what_is_proposed_next(monkeypatch):
    monkeypatch.setitem(objectives._CFG, "hr_reject_below", 1.01)
    st = main.run_simulation(main.new_state(SC["S2"]))
    assert st["rejected_count"] >= 1
    assert any("HR is not satisfied" in m["text"] for m in st["transcript"] if m["role"] == "hr")
    assert st["status"] != "resolved" or st["final_agreement"] is None or st["rejected_proposals"]
