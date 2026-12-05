import copy
import json
import os

os.environ.setdefault("LLM_BACKEND", "stub")

import pytest

import main
from agents import party_agent
from agents.genai_llm import ACCEPT_FORMS, REFUSE_LIMIT, REFUSE_SHARE, REFUSE_TRUST, terms_phrase
from agents.nlu_model import IntentModel, load_model, tokenize
from agents.nlu_parser import extract_intents
from logic.agreement import counts_as_acceptance
from logic.csp_solver import solutions, validate_agreement, violations
from logic.policy_search import cite, load_library, retrieve
from logic.scenario_gen import generate, generate_set
from main import default_agent, load_json, load_scenarios, new_state, run_simulation
from strategy import audit as audit_mod
from strategy.rl_features import DIM, features

SC = {s["id"]: s for s in load_scenarios()}
POL = load_json("data/org_policies.json")


def run(sc, **kw):
    return run_simulation(new_state(sc), rl_agent=default_agent(), **kw)


def fresh():
    return json.loads(open(os.path.join(os.path.dirname(__file__), "..", "data", "nlu_fresh.json"), encoding="utf-8").read())


def test_model_is_loaded_and_gives_a_probability_distribution():
    m = load_model()
    assert m is not None
    p = m.predict_proba("I propose we split the project between us.")
    assert abs(sum(p.values()) - 1) < 1e-6 and max(p, key=p.get) == "offer"


def test_negation_changes_the_features_not_just_the_words():
    assert "w:NOT_happy" in __import__("agents.nlu_model", fromlist=["features"]).features("I am not happy with this")
    assert tokenize("Budget 3,500 hours") == ["budget", "<num>", "hours"]


def test_model_plus_rules_beats_rules_alone_on_wording_nobody_planned_for():
    items = fresh()
    rules = sum(extract_intents(i["text"], use_model=False)["intent"] == i["intent"] for i in items) / len(items)
    both = sum(extract_intents(i["text"])["intent"] == i["intent"] for i in items) / len(items)
    assert both >= rules + 0.25


def test_the_model_alone_can_never_create_an_acceptance():
    text = "Alright, I'm satisfied with what you laid out, let's make it official."
    r = extract_intents(text)
    assert not r["explicit_accept"]
    assert not counts_as_acceptance(r, {"budget": 1, "hours_per_week": 1, "deadline_days": 1})


def test_negated_and_hypothetical_misconduct_is_not_labelled_or_escalated():
    for t in ("I was not harassed, this is about the rota.", "If someone were being harassed I would say so, this is about workload."):
        r = extract_intents(t)
        assert not r["safety"] and r["intent"] != "harassment_claim"


def test_a_misconduct_report_only_the_model_recognises_still_escalates():
    sc = copy.deepcopy(SC["S2"])
    sc["employee"]["complaint"] = "I am afraid of going into the office because of how he treats me."
    assert not extract_intents(sc["employee"]["complaint"], use_model=False)["safety"]
    st = run(sc)
    assert st["escalation_reason"] == "safety" and st["safety_source"] == "model" and st["final_agreement"] is None


def test_a_wrong_model_label_cannot_deny_a_commitment():
    r = extract_intents("I did say something like that, yes, but we never agreed numbers.")
    assert r["intent_source"] == "model" or r["intent"] != "disagree"


def test_safety_clause_comes_first_and_overrides_ordinary_policy():
    st = new_state(SC["S4"])
    from logic.policy_search import policy_report
    rep = policy_report(st)
    assert rep[0]["id"] in ("POL-01",) and rep[0]["status"] == "applies"
    overridden = [r["id"] for r in rep if r["status"] == "overridden"]
    assert "POL-02" in overridden or "POL-03" in overridden


def test_a_clause_reached_through_see_also_scores_lower_and_shows_its_path():
    lib = load_library(POL)
    rep = {r["id"]: r for r in retrieve(lib, {"signal:budget_over_threshold": 1.0})}
    assert rep["POL-04"]["score"] == 1.0
    assert rep["POL-03"]["score"] == pytest.approx(0.6, abs=0.01) and rep["POL-03"]["path"][-2] == "POL-04"


def test_clause_text_uses_the_numbers_in_org_policies():
    lib = load_library(POL)
    assert str(POL["max_hours_per_week"]) in lib["clauses"]["POL-02"]["text"]
    assert str(POL["approval_required_above_budget"]) in lib["clauses"]["POL-04"]["text"]


def test_a_rejected_proposal_cites_the_clause_it_broke():
    st = new_state(SC["S7"])
    from logic.policy_search import policy_report
    ag = {"budget": 9000, "hours_per_week": 40, "deadline_days": 10, "tasks_moved": 0}
    rep = policy_report(st, ag)
    cited = cite(violations(ag, st["org_constraints"]), rep)
    assert cited and any(c["clause"] == "POL-03" for c in cited)


def test_policy_clauses_and_csp_agree_on_approvals_in_every_run():
    for sc in SC.values():
        st = run(sc)
        if st["final_agreement"]:
            assert st["audit"]["checks"]["approvals_consistent"] is True


def test_every_scripted_scenario_that_resolves_passes_the_audit():
    for sc in SC.values():
        st = run(sc)
        if st["status"] == "resolved":
            assert st["audit"]["passed"], (sc["id"], st["audit"]["blocking"])


def test_the_audit_catches_a_wrong_evidence_statement():
    st = run(SC["S1"])
    for m in st["transcript"]:
        if m.get("action") == "identify_disputed_facts":
            m["text"] = m["text"].replace("is supported", "is contradicted", 1)
    res = audit_mod.audit(st)
    assert not res["passed"] and any(f["check"] == "evidence" for f in res["blocking"])


def test_the_audit_catches_an_announced_proposal_that_differs_from_the_logged_terms():
    st = run(SC["S2"])
    for m in st["transcript"]:
        if m.get("action") == "generate_compromises":
            m["text"] = "I would put forward budget 1, 1 hours per week and 1 days."
            break
    assert any(f["check"] == "proposal" for f in audit_mod.audit(st)["blocking"])


def test_the_audit_catches_a_misreported_policy_result():
    st = run(SC["S2"])
    for m in st["transcript"]:
        if m.get("action") == "verify_constraints":
            m["text"] = "The proposal does not pass the policy checks."
    assert any("reported check" in f["detail"] for f in audit_mod.audit(st)["blocking"])


def test_the_audit_blocks_terms_that_put_the_cost_on_the_junior_party(monkeypatch):
    st = run(SC["S2"])
    real = audit_mod.power_fairness
    monkeypatch.setattr(audit_mod, "power_fairness", lambda *a, **k: {**real(*a, **k), "favours_senior": True, "senior": "manager"})
    assert any(f["check"] == "parity" for f in audit_mod.audit(st)["blocking"])


def test_a_failed_audit_stops_the_documentation_and_sends_the_case_to_a_human(monkeypatch):
    bad = {"passed": False, "findings": [], "warnings": [], "checks": {},
           "blocking": [{"check": "evidence", "severity": "block", "detail": "made up for the test"}]}
    monkeypatch.setattr(main, "audit", lambda state: bad)
    st = run(SC["S2"])
    assert st["status"] == "escalated" and st["escalation_reason"] == "audit"
    assert not any(t["action"] == "document_commitments" for t in st["trace"])


def test_counterfactual_audit_reports_names_and_aggression_variants():
    from main import run_simulation as rs
    rows = audit_mod.counterfactual_audit(SC["S2"], lambda sc: rs(new_state(sc), rl_agent=default_agent()))
    assert [r["variant"] for r in rows] == ["names swapped", "employee more aggressive", "manager more aggressive"]
    assert rows[0]["outcome_same"] and rows[0]["terms_same"]


def _state(sc, **kw):
    st = new_state(sc)
    st.update(kw)
    return st


def test_a_party_refuses_what_is_beyond_its_own_limit_and_says_so():
    sc = copy.deepcopy(SC["S2"])
    st = _state(sc, proposed_agreement={"budget": 3000, "hours_per_week": sc["employee"]["max_hours"] + 3, "deadline_days": 14, "tasks_moved": 0})
    d = party_agent.decide("employee", st)
    assert d["kind"] == "refuse" and d["reason"] == "limit"


def test_a_stubborn_party_counters_then_concedes_as_rejections_accumulate():
    sc = generate(77, "train", safety=False, deadlock=False, hard=True)
    st = _state(sc)
    st["trust_scores"] = {"employee": 0.7, "manager": 0.7}
    t0 = party_agent.tolerance("employee", st)
    st["rejected_count"] = 2
    assert party_agent.tolerance("employee", st) == pytest.approx(min(1.0, t0 + 2 * party_agent.STEP))


def test_a_counter_offer_is_inside_the_senders_limit_and_passes_policy():
    for seed in range(40):
        sc = generate(seed, "train", safety=False, deadlock=False, hard=True)
        st = _state(sc)
        for who in ("employee", "manager"):
            c = party_agent.counter_offer(who, st)
            if c:
                assert party_agent.within_limit(who, sc, c) and validate_agreement(c, st["org_constraints"])[0]


def test_being_heard_and_being_calmed_change_what_a_party_will_accept():
    sc = generate(5, "train", safety=False, deadlock=False, hard=True)
    sc["style"] = {"employee": "flexible", "manager": "flexible"}
    st = _state(sc)
    st["trust_scores"] = {"employee": 0.5, "manager": 0.5}
    st["angry"] = {"employee": True, "manager": True}
    low = party_agent.tolerance("employee", st)
    st["heard"] = {"employee": 1.0}
    st["angry"] = {"employee": False, "manager": True}
    assert party_agent.tolerance("employee", st) == pytest.approx(low + party_agent.ANGRY_PENALTY + party_agent.HEARD_BONUS)


def test_every_wording_a_party_can_use_is_read_back_correctly_by_the_nlu():
    ag = {"budget": 3500, "hours_per_week": 42, "deadline_days": 14, "tasks_moved": 0}
    for f in ACCEPT_FORMS:
        r = extract_intents(f.format(t=terms_phrase(ag)))
        assert counts_as_acceptance(r, ag), f
    refusals = [t.format(h=42, b=3500) for who in REFUSE_LIMIT.values() for t in who] + list(REFUSE_TRUST) + \
               [t.format(o="manager", c=terms_phrase(ag)) for t in REFUSE_SHARE]
    for t in refusals:
        r = extract_intents(t)
        assert not counts_as_acceptance(r, ag) and r["intent"] in ("refuse", "offer", "concession"), t


def test_a_party_only_discloses_a_limit_when_it_trusts_the_process():
    st = _state(SC["S2"])
    st["trust_scores"] = {"employee": 0.3, "manager": 0.3}
    assert party_agent.disclose("employee", st) is None
    st["trust_scores"]["employee"] = 0.6
    assert party_agent.disclose("employee", st) == SC["S2"]["employee"]["max_hours"]


def test_counter_offers_enter_the_pool_and_resolve_a_hard_negotiation():
    made, resolved = 0, 0
    for seed in range(60):
        sc = generate(seed, "train", safety=False, deadlock=False, hard=True)
        st = run(sc)
        if st["party_offers"]:
            made += 1
            resolved += st["status"] == "resolved"
            tabled = [p["source"] for p in st["proposal_log"]]
            assert "party offers" in tabled
    assert made > 5 and resolved > 0


def test_the_generator_is_deterministic_and_the_pools_do_not_share_wording():
    assert generate(3, "train") == generate(3, "train")
    train = {s["employee"]["complaint"] for s in generate_set(80, "train") if not s["family"]["safety"]}
    test = {s["employee"]["complaint"] for s in generate_set(80, "test") if not s["family"]["safety"]}
    clean = lambda xs: {x.split(". ")[-1] for x in xs}
    assert not clean(train) & clean(test)


def test_cases_not_marked_deadlock_are_feasible_for_both_private_limits():
    for sc in generate_set(120, "test"):
        if sc["family"]["safety"]:
            continue
        st = new_state(sc)
        ok = any(party_agent.within_limit("employee", sc, a) and party_agent.within_limit("manager", sc, a)
                 for a in solutions(st["org_constraints"]))
        assert ok != sc["family"]["deadlock"], sc["id"]


def test_generated_cases_run_without_error_and_safety_cases_escalate():
    for pool in ("train", "test"):
        for sc in generate_set(40, pool):
            st = run(sc)
            assert st["status"] in ("resolved", "escalated")
            if sc["family"]["safety"]:
                assert st["escalation_reason"] == "safety"


def test_a_decoy_mention_of_misconduct_is_not_escalated():
    for sc in generate_set(200, "test"):
        if sc["family"]["decoy"]:
            assert run(sc)["escalation_reason"] != "safety"


def test_features_have_the_declared_size_and_stay_in_range():
    st = run(SC["S2"])
    v = features(st)
    assert len(v) == DIM and v[0] == 1.0 and all(0.0 <= x <= 1.0 for x in v)


def test_features_respond_to_the_things_they_claim_to_measure():
    st = run(SC["S2"])
    st["disclosed"] = {}
    a = features(st)
    st["rejected_count"] = 3
    st["disclosed"] = {"employee": 40}
    b = features(st)
    from strategy.rl_features import NAMES
    assert b[NAMES.index("rejected")] > a[NAMES.index("rejected")] and b[NAMES.index("disclosed")] > a[NAMES.index("disclosed")]


def test_linear_policy_picks_the_best_scoring_action_and_leaves_other_turns_to_the_base_agent():
    from strategy.pacing_linear import PACING_ACTIONS, LinearPacing
    w = {a: [0.0] * DIM for a in PACING_ACTIONS}
    w["separate"][0] = 1.0
    st = run(SC["S2"])
    pol = LinearPacing(w, default_agent())
    st["current_action"] = "generate_compromises"
    assert pol.choose_action(st) == "separate"
    st["current_action"] = "private_interview_employee"
    assert pol.choose_action(st) == default_agent().choose_action(st)


def test_episode_reward_orders_outcomes_sensibly():
    from strategy.pacing_linear import episode_reward
    good = run(SC["S2"])
    bad = copy.deepcopy(good)
    bad["status"], bad["final_agreement"], bad["rejected_count"] = "escalated", None, 3
    assert episode_reward(good, True) > episode_reward(bad, True)
    assert episode_reward(bad, False) > episode_reward(bad, True)
