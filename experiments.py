import argparse
import copy
import json
import os
import random
from pathlib import Path

from logic.csp_solver import build_constraints, solutions, validate_agreement
from logic.game_theory import party_utility, power_fairness
from main import load_json, load_scenarios, new_state, run_simulation
from strategy.pacing import PACING_ACTIONS, PacingPolicy, Q_PATH, load_best_policy, load_policy, pacing_key
from strategy.rl_policy import ACTIONS, RLAgent

BASE = Path(__file__).resolve().parent


class RandomTactics:

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def choose_action(self, state):
        return self.rng.choice([a for a in ACTIONS if a != "escalate"])


def make_variants(scenarios, policies, per=12, seed=7):
    rng = random.Random(seed)
    out = []
    for sc in scenarios:
        if sc["category"] == "safety":
            continue
        for k in range(per):
            v = copy.deepcopy(sc)
            v["id"] = f"{sc['id']}.{k + 1}"
            v["employee"]["max_hours"] = rng.choice([36, 38, 40, 42, 44, 45])
            v["manager"]["max_budget"] = rng.choice([2000, 3000, 4000, 5000, 6500, 7500])
            trust = {"employee": rng.choice([0.25, 0.4, 0.5, 0.7]), "manager": rng.choice([0.25, 0.4, 0.5, 0.7])}
            v["initial_trust"] = trust
            if rng.random() < 0.25 and len(v["options"]) > 1:
                v["options"] = v["options"][1:]
            c = build_constraints(policies, v)
            c["commitments"] = []
            v["solvable"] = any(a["hours_per_week"] <= v["employee"]["max_hours"] and a["budget"] <= v["manager"]["max_budget"]
                                for a in solutions(c))
            out.append(v)
    return out


def run_condition(name, variants, agent, policies):
    kw = {"loop_rl": {}, "toy_rl": {}, "no_pacing": {"pacing": False}, "random_pacing": {},
          "no_policy_check": {"enforce_policy": False}}[name]
    rows = []
    for i, v in enumerate(variants):
        ag = RandomTactics(1000 + i) if name == "random_pacing" else (agent["loop"] if name == "loop_rl" else agent["toy"])
        st = run_simulation(new_state(v, policies), rl_agent=ag, **kw)
        final = (st.get("final_agreement") or {}).get("terms")
        reference = build_constraints(policies, st["scenario"])
        fair = power_fairness(final, v, reference) if final else None
        rows.append({
            "favours_senior": bool(fair and fair["favours_senior"]), "regret_difference": (fair or {}).get("difference"),
            "variant": v["id"], "solvable": v["solvable"], "status": st["status"], "turns": st["turn"],
            "rejected": st["rejected_count"], "pacing_steps": sum(t["action"] == "pacing" for t in st["trace"]),
            "violates_policy": bool(final) and not validate_agreement(final, reference)[0],
            "gap": (abs(party_utility(final, "employee", v) - party_utility(final, "manager", v)) if final else None),
        })
    return rows


def summarize(rows):
    n = len(rows)
    resolved = [r for r in rows if r["status"] == "resolved"]
    solv = [r for r in rows if r["solvable"]]
    unsolv = [r for r in rows if not r["solvable"]]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    return {
        "runs": n,
        "agreement_rate": round(len(resolved) / n, 3),
        "agreement_rate_when_solvable": round(sum(r["status"] == "resolved" for r in solv) / len(solv), 3) if solv else None,
        "agreements_when_unsolvable": sum(r["status"] == "resolved" for r in unsolv),
        "policy_violations_in_agreements": sum(r["violates_policy"] for r in resolved),
        "mean_turns": mean([r["turns"] for r in rows]),
        "mean_rejected_proposals": mean([r["rejected"] for r in rows]),
        "mean_pacing_steps": mean([r["pacing_steps"] for r in rows]),
        "mean_fairness_gap": mean([r["gap"] for r in resolved if r["gap"] is not None]),
        "agreements_favouring_the_senior_party": sum(r["favours_senior"] for r in resolved),
        "mean_regret_difference": mean([r["regret_difference"] for r in resolved if r["regret_difference"] is not None]),
    }


class _Explorer:

    def __init__(self, q, base, eps, rng):
        self.q, self.base, self.eps, self.rng, self.visits = q, base, eps, rng, []

    def choose_action(self, state):
        if state.get("current_action") != "generate_compromises":
            return self.base.choose_action(state)
        key = pacing_key(state)
        row = self.q.setdefault(key, {a: 0.0 for a in PACING_ACTIONS})
        if self.rng.random() < self.eps:
            a = self.rng.choice(PACING_ACTIONS)
        else:
            a = max(PACING_ACTIONS, key=lambda x: (row[x], x == "propose"))
        if state.get("pacing_steps", 0) < 2:
            self.visits.append((key, a))
        return a


def train_pacing(policies, episodes=3000, seed=101, alpha=0.1):
    rng = random.Random(seed)
    variants = make_variants(load_scenarios(), policies, per=40, seed=seed)
    base, q = RLAgent(episodes=4000), {}
    for ep in range(episodes):
        v = rng.choice(variants)
        agent = _Explorer(q, base, eps=max(0.05, 0.4 * (1 - ep / episodes)), rng=rng)
        st = run_simulation(new_state(v, policies), rl_agent=agent)
        pauses = sum(t["action"] == "pacing" for t in st["trace"])
        reward = (10.0 if st["status"] == "resolved" else -5.0) - 0.3 * pauses
        for key, a in agent.visits:
            q[key][a] += alpha * (reward - q[key][a])
    return q


def run_all(per=12, seed=7):
    previous = os.environ.get("LLM_BACKEND")
    os.environ["LLM_BACKEND"] = "stub"
    try:
        return _run_all(per, seed)
    finally:
        if previous is None:
            os.environ.pop("LLM_BACKEND", None)
        else:
            os.environ["LLM_BACKEND"] = previous


def _run_all(per, seed):
    policies = load_json("data/org_policies.json")
    variants = make_variants(load_scenarios(), policies, per, seed)
    toy = RLAgent(episodes=4000)
    agent = {"toy": toy, "loop": load_best_policy(toy)}
    names = ("loop_rl", "toy_rl", "no_pacing", "random_pacing", "no_policy_check")
    return {n: summarize(run_condition(n, variants, agent, policies)) for n in names}, len(variants)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seeds", type=int, default=5, help="number of different variant draws for the agreement-rate spread")
    ap.add_argument("--train", action="store_true", help="retrain data/pacing_q.json first (about a minute)")
    args = ap.parse_args()
    if args.train:
        q = train_pacing(load_json("data/org_policies.json"))
        Q_PATH.write_text(json.dumps({"episodes": 3000, "seed": 101, "q": q}, indent=1), encoding="utf-8")
        print(f"trained {len(q)} states, saved {Q_PATH.name}")
    results, n = run_all(args.per, args.seed)
    print(f"{n} scenario variants, seed {args.seed}, offline scripted participants")
    keys = list(next(iter(results.values())))
    print(f"{'':34}" + "".join(f"{c:>18}" for c in results))
    for k in keys:
        print(f"{k:34}" + "".join(f"{str(results[c][k]):>18}" for c in results))
    spread = {c: [] for c in results}
    for k in range(args.seeds):
        res, _ = run_all(args.per, args.seed + k)
        for c, r in res.items():
            spread[c].append(r["agreement_rate"])
    print(f"\nagreement rate over {args.seeds} different variant draws (min / mean / max):")
    for c, v in spread.items():
        print(f"  {c:16} {min(v):.3f} / {sum(v) / len(v):.3f} / {max(v):.3f}")
    out = BASE / "reports" / "experiments.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"variants": n, "seed": args.seed, "results": results,
                               "agreement_rate_by_draw": spread}, indent=2), encoding="utf-8")
    print(f"saved {out.relative_to(BASE)}")


if __name__ == "__main__":
    main()
