from strategy.bayes_trust import (clarifying_questions, init_beliefs, interest_ledger, strategic_shift,
                                   trust_value, update_trust)
from strategy.rl_policy import RLAgent, compare_with_baselines
from logic.search_graph import KnowledgeGraph, analyze_claims
from main import load_scenarios


def mk(speaker="employee"):
    s = {"current_speaker": speaker, "trust_scores": {"employee": 0.5, "manager": 0.5}}
    init_beliefs(s)
    return s


def test_blame_lowers_trust_accept_raises():
    s = mk()
    update_trust(s, {"intent": "blame"})
    assert s["trust_scores"]["employee"] < 0.5
    s2 = mk()
    update_trust(s2, {"intent": "accept"})
    assert s2["trust_scores"]["employee"] > 0.5


def test_belief_is_a_distribution():
    s = mk()
    for it in ("blame", "threat", "accept", "statement"):
        update_trust(s, {"intent": it})
    assert abs(sum(s["trust_belief"]["employee"]) - 1) < 1e-9
    assert 0 <= s["willingness"]["employee"] <= 1


def test_unknown_intent_ignored():
    s = mk()
    update_trust(s, {"intent": "unknown"})
    assert s["trust_scores"]["employee"] == 0.5


def test_rl_beats_baselines_in_simulator():
    agent = RLAgent(episodes=3000)
    res = compare_with_baselines(agent, episodes=400)
    assert res["q_learning"]["avg_reward"] > res["random"]["avg_reward"]
    assert res["q_learning"]["avg_reward"] > res["always_propose"]["avg_reward"]


def test_rl_never_escalates_without_safety():
    agent = RLAgent(episodes=500)
    state = {"trust_scores": {"employee": 0.1, "manager": 0.1}, "phase": "joint_negotiation"}
    assert agent.choose_action(state) != "escalate"


def test_graph_claim_status_and_bfs():
    sc = load_scenarios()[0]
    g = KnowledgeGraph.from_scenario(sc)
    assert g.check_claim("C1")[0] == "contradicted"
    assert g.check_claim("C2")[0] == "supported"
    assert g.bfs("F2")[0] == ("F2", 0)
    rep = analyze_claims({"scenario": sc})
    assert len(rep) == 3 and g.unverified_commitments() == ["K1"]


def _run_intents(who, seq):
    s = mk(who)
    for it in seq:
        update_trust(s, {"intent": it})
    return s


def test_strategic_opening_detected_only_when_hard_line_is_followed_by_softening():
    assert strategic_shift(_run_intents("employee", ["threat", "statement", "concession"]), "employee")
    assert not strategic_shift(_run_intents("employee", ["concession", "accept"]), "employee")
    assert not strategic_shift(_run_intents("employee", ["threat", "refuse"]), "employee")


def test_willingness_rises_after_softening():
    s = _run_intents("employee", ["refuse", "concession", "accept"])
    assert s["willingness"]["employee"] > 0.5


def test_ledger_separates_stated_inferred_and_speculative():
    sc = next(x for x in load_scenarios() if x["id"] == "S1")
    levels = [r["level"] for r in interest_ledger({"scenario": sc})]
    assert levels.count("stated") == 2 and levels.count("inferred") == 2 and levels.count("speculative") == 1


def test_questions_asked_for_unverified_commitment_and_contradicted_claim():
    sc = next(x for x in load_scenarios() if x["id"] == "S1")
    state = {"scenario": sc, "claim_report": analyze_claims({"scenario": sc})}
    init_beliefs(state)
    qs = clarifying_questions(state)
    assert any("not documented" in q for q in qs) and any("contradict" in q for q in qs)


def test_rl_state_includes_hostility_and_open_issue():
    from strategy.rl_policy import state_key
    sc = next(x for x in load_scenarios() if x["id"] == "S1")
    st = {"trust_scores": {"employee": .5, "manager": .5}, "phase": "joint_negotiation", "scenario": sc,
          "extracted_intents": [{"speaker": "employee", "intent": "blame", "sentiment": -0.3}]}
    assert state_key(st) == ("M", "proposal", 1, 1)


def test_rl_beats_a_hand_written_rule_in_the_simulator():
    res = compare_with_baselines(RLAgent(episodes=3000), episodes=400)
    assert res["q_learning"]["avg_reward"] > res["hand_written_rule"]["avg_reward"]
