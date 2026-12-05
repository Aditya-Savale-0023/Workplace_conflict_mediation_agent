import json
from pathlib import Path

from logic.csp_solver import build_constraints, validate_agreement
from logic.game_theory import DISAGREEMENT, bargain, candidate_pool, choose_proposal, minimax_score, party_utility

BASE = Path(__file__).resolve().parents[1]
SCENARIOS = {s["id"]: s for s in json.loads((BASE / "data/scenarios.json").read_text(encoding="utf-8"))}
POLICIES = json.loads((BASE / "data/org_policies.json").read_text(encoding="utf-8"))


def test_candidate_pool_is_feasible_and_sorted_by_maximin():
    for sid in ("S1", "S2", "S7"):
        sc = SCENARIOS[sid]
        c = build_constraints(POLICIES, sc)
        pool = candidate_pool(sc, c)
        assert pool and all(validate_agreement(a, c)[0] for a in pool)
        scores = [minimax_score(a, sc) for a in pool]
        assert scores == sorted(scores, reverse=True)


def test_maximin_never_picks_an_infeasible_option():
    sc = SCENARIOS["S2"]
    c = build_constraints(POLICIES, sc)
    pick = choose_proposal(sc["options"], sc, c)
    assert pick["hours_per_week"] <= 45


def test_bargaining_agrees_in_round_one_when_all_offers_beat_disagreement():
    sc = SCENARIOS["S2"]
    pool = candidate_pool(sc, build_constraints(POLICIES, sc))
    out = bargain(pool, sc)
    assert out["agreed"] and out["path"][0]["round"] == 1
    assert all(party_utility(out["agreement"], p, sc) >= DISAGREEMENT for p in ("employee", "manager"))


def test_bargaining_uses_counter_offers_when_the_first_offer_is_refused():
    sc = SCENARIOS["S2"]
    good = {"budget": 3500, "hours_per_week": 42, "deadline_days": 14}
    bad_for_manager = {"budget": 9000, "hours_per_week": 30, "deadline_days": 30}
    out = bargain([good, bad_for_manager], sc, first="employee")
    assert out["agreed"] and out["agreement"] == good


def test_bargaining_with_no_acceptable_offer_ends_without_agreement():
    sc = SCENARIOS["S2"]
    awful = {"budget": 9000, "hours_per_week": 70, "deadline_days": 1}
    out = bargain([awful], sc)
    assert not out["agreed"] and out["agreement"] is None


def test_utilities_do_not_read_hidden_goals():
    sc = json.loads(json.dumps(SCENARIOS["S1"]))
    ag = {"budget": 3000, "hours_per_week": 40, "deadline_days": 10}
    before = party_utility(ag, "employee", sc), party_utility(ag, "manager", sc)
    sc["employee"]["hidden_goal"] = sc["manager"]["hidden_goal"] = "something else entirely"
    sc["employee"]["private_info"] = sc["manager"]["private_info"] = "nothing"
    assert (party_utility(ag, "employee", sc), party_utility(ag, "manager", sc)) == before
