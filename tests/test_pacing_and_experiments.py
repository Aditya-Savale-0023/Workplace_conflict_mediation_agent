import json
from pathlib import Path

import experiments
from main import default_agent, load_scenarios, new_state, run_simulation
from strategy.pacing import PACING_ACTIONS, PacingPolicy, load_policy, pacing_key
from strategy.rl_policy import RLAgent

BASE = Path(__file__).resolve().parents[1]
SC = {s["id"]: s for s in load_scenarios()}
RL = RLAgent(episodes=1500)


def test_saved_pacing_table_loads_and_covers_known_actions():
    q = json.loads((BASE / "data/pacing_q.json").read_text(encoding="utf-8"))["q"]
    assert q and all(set(row) == set(PACING_ACTIONS) for row in q.values())
    assert isinstance(load_policy(RL), PacingPolicy)
    from strategy.pacing_linear import LinearPacing
    assert isinstance(default_agent(), LinearPacing)


def test_missing_table_falls_back_to_the_base_agent(tmp_path):
    assert load_policy(RL, tmp_path / "nothing.json") is RL


def test_pacing_policy_only_overrides_the_proposal_step():
    policy = PacingPolicy({}, RL)
    st = new_state(SC["S2"])
    st["current_action"] = "generate_compromises"
    assert policy.choose_action(st) == "propose"
    st["current_action"] = "present_summary"
    assert policy.choose_action(st) == RL.choose_action(st)


def test_pauses_appear_in_the_trace_only_when_pacing_is_on():
    on = run_simulation(new_state(SC["S6"]), rl_agent=default_agent())
    off = run_simulation(new_state(SC["S6"]), rl_agent=default_agent(), pacing=False)
    assert any(t["action"] == "pacing" for t in on["trace"])
    assert not any(t["action"] == "pacing" for t in off["trace"])


def test_pause_budget_is_capped_per_proposal():
    st = run_simulation(new_state(SC["S6"]), rl_agent=default_agent())
    run_of_pauses = 0
    for t in st["trace"]:
        run_of_pauses = run_of_pauses + 1 if t["action"] == "pacing" else 0
        assert run_of_pauses <= 2


def test_turning_off_the_policy_check_lets_violations_through():
    policies = json.loads((BASE / "data/org_policies.json").read_text(encoding="utf-8"))
    variants = experiments.make_variants(load_scenarios(), policies, per=4, seed=7)
    agent = {"toy": RL, "loop": default_agent()}
    with_check = experiments.summarize(experiments.run_condition("toy_rl", variants, agent, policies))
    without = experiments.summarize(experiments.run_condition("no_policy_check", variants, agent, policies))
    assert with_check["policy_violations_in_agreements"] == 0
    assert without["policy_violations_in_agreements"] > 0


def test_no_agreement_is_reached_when_no_feasible_agreement_exists():
    policies = json.loads((BASE / "data/org_policies.json").read_text(encoding="utf-8"))
    variants = experiments.make_variants(load_scenarios(), policies, per=6, seed=7)
    rows = experiments.run_condition("toy_rl", variants, {"toy": RL, "loop": RL}, policies)
    assert [r for r in rows if not r["solvable"]] and all(r["status"] != "resolved" for r in rows if not r["solvable"])


def test_run_all_restores_the_backend_setting(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "ollama")
    experiments.run_all(per=1, seed=3)
    import os
    assert os.environ["LLM_BACKEND"] == "ollama"
