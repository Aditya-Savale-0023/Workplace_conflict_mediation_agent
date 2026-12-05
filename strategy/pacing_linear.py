from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from pathlib import Path

from strategy.rl_features import DIM, features

PACING_ACTIONS = ["propose", "summarize", "ask_clarification", "deescalate", "separate"]
PATH = Path(__file__).resolve().parents[1] / "data" / "pacing_linear.json"


def episode_reward(state, feasible):
    pauses = sum(t["action"] == "pacing" for t in state["trace"])
    r = -1.0 * state["rejected_count"] - 0.25 * pauses
    if state["status"] == "resolved":
        r += 6.0
        reg = (state.get("final_agreement") or {}).get("terms")
        if reg:
            from logic.game_theory import power_fairness
            f = power_fairness(reg, state["scenario"], state["org_constraints"])
            r += 2.0 * (1 - min(1.0, abs(f["difference"])))
    elif feasible:
        r -= 6.0
    return r


class LinearPacing:
    def __init__(self, weights, base, eps=0.0, rng=None, record=None):
        self.w = weights
        self.base, self.eps, self.rng, self.record = base, eps, rng, record

    def q(self, phi):
        return {a: sum(wi * xi for wi, xi in zip(self.w[a], phi)) for a in PACING_ACTIONS}

    def choose_action(self, state):
        if state.get("current_action") != "generate_compromises":
            return self.base.choose_action(state)
        phi = features(state)
        if self.rng is not None and self.rng.random() < self.eps:
            a = self.rng.choice(PACING_ACTIONS)
        else:
            qs = self.q(phi)
            a = max(PACING_ACTIONS, key=lambda x: (qs[x], x == "propose"))
        if self.record is not None and state.get("pacing_steps", 0) < 2:
            self.record.append((phi, a))
        return a


def load_weights(path=PATH):
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {a: raw["weights"][a] for a in PACING_ACTIONS}
    except (OSError, ValueError, KeyError):
        return None


def train(episodes=2500, seed=101, alpha=0.04, alpha_end=0.004, log=None):
    from logic.csp_solver import solutions
    from logic.scenario_gen import generate
    from main import default_agent, new_state, run_simulation
    rng = random.Random(seed)
    base = default_agent()
    w = {a: [0.0] * DIM for a in PACING_ACTIONS}
    pool = []
    i = 0
    while len(pool) < 400:
        sc = generate(10_000 + i, "train", safety=False)
        i += 1
        if sc["family"]["hard"] or rng.random() < 0.6:
            pool.append(sc)
    avg = 0.0
    for ep in range(episodes):
        sc = rng.choice(pool)
        rec = []
        pol = LinearPacing(w, base, eps=max(0.08, 0.5 * (1 - ep / episodes)), rng=rng, record=rec)
        st = run_simulation(new_state(sc), rl_agent=pol)
        R = episode_reward(st, feasible=not sc["family"]["deadlock"])
        avg = 0.98 * avg + 0.02 * R
        for k, (phi, a) in enumerate(rec):
            later_pauses = sum(1 for _, b in rec[k + 1:] if b != "propose")
            G = R
            pred = sum(wi * xi for wi, xi in zip(w[a], phi))
            err = G - pred
            step = alpha + (alpha_end - alpha) * ep / max(1, episodes - 1)
            for j in range(DIM):
                w[a][j] += step * err * phi[j]
        if log and ep % 500 == 0:
            log(f"episode {ep}  running mean reward {avg:.2f}")
    return w


class ForceFirst:

    def __init__(self, first, then, base):
        self.first, self.then, self.base, self.phi, self.done = first, then, base, None, False

    def choose_action(self, state):
        if state.get("current_action") != "generate_compromises":
            return self.base.choose_action(state)
        if not self.done and state.get("pacing_steps", 0) == 0:
            self.done = True
            self.phi = features(state)
            return self.first
        return self.then.choose_action(state)


def _solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / M[r][r]
    return x


def train_rollout(scenarios=800, rounds=2, seed=101, ridge=2.0, log=None):
    from logic.scenario_gen import generate
    from main import default_agent, new_state, run_simulation
    from strategy.pacing import load_policy
    rng = random.Random(seed)
    base = default_agent()
    pool, i = [], 0
    while len(pool) < scenarios:
        sc = generate(10_000 + i, "train", safety=False)
        i += 1
        if sc["family"]["hard"] or rng.random() < 0.6:
            pool.append(sc)
    cont = load_policy(base)
    w = None
    for rd in range(rounds):
        X, Y = {a: [] for a in PACING_ACTIONS}, {a: [] for a in PACING_ACTIONS}
        for k, sc in enumerate(pool):
            rets, phi = {}, None
            for a in PACING_ACTIONS:
                pol = ForceFirst(a, cont, base)
                st = run_simulation(new_state(sc), rl_agent=pol)
                if pol.phi is None:
                    break
                phi = pol.phi
                rets[a] = episode_reward(st, feasible=not sc["family"]["deadlock"])
            if len(rets) < len(PACING_ACTIONS):
                continue
            mean = sum(rets.values()) / len(rets)
            for a in PACING_ACTIONS:
                X[a].append(phi)
                Y[a].append(rets[a] - mean)
            if log and k % 200 == 0:
                log(f"round {rd + 1}  scenario {k}/{len(pool)}")
        w = {}
        for a in PACING_ACTIONS:
            A = [[sum(x[i] * x[j] for x in X[a]) + (ridge if i == j else 0.0) for j in range(DIM)] for i in range(DIM)]
            b = [sum(x[i] * y for x, y in zip(X[a], Y[a])) for i in range(DIM)]
            w[a] = _solve(A, b)
        cont = LinearPacing(w, base)
    return w


def save(w, path=PATH, meta=None):
    from strategy.rl_features import NAMES
    Path(path).write_text(json.dumps({"features": NAMES, "weights": {a: [round(x, 4) for x in w[a]] for a in PACING_ACTIONS},
                                      "meta": meta or {}}, indent=1), encoding="utf-8")


class Fixed:
    def __init__(self, base, fn):
        self.base, self.fn = base, fn

    def choose_action(self, state):
        return self.fn(state) if state.get("current_action") == "generate_compromises" else self.base.choose_action(state)


def hand_rule(state):
    from strategy.rl_policy import is_hostile, open_issue
    if state.get("pacing_steps", 0) >= 1:
        return "propose"
    if is_hostile(state):
        return "deescalate"
    if open_issue(state):
        return "ask_clarification"
    return "summarize"


def bootstrap_ci(xs, n=2000, seed=0):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return statistics.mean(xs), means[int(0.025 * n)], means[int(0.975 * n)]


def evaluate(n=200, pool="test", seed0=50_000, weights=None, log=print):
    from logic.scenario_gen import generate
    from main import default_agent, load_scenarios, new_state, run_simulation
    from strategy.pacing import load_policy
    base = default_agent()
    weights = weights or load_weights()
    rng = random.Random(3)
    policies = {
        "no pacing (propose at once)": ("nopace", None),
        "random tactic": ("run", Fixed(base, lambda s: rng.choice(PACING_ACTIONS))),
        "hand-written rule": ("run", Fixed(base, hand_rule)),
        "previous: 5-variable table": ("run", load_policy(base)),
    }
    if weights:
        policies["richer state, linear Q"] = ("run", LinearPacing(weights, base))
    scen = []
    if pool == "hand":
        scen = [s for s in load_scenarios() if s["category"] != "safety"]
    else:
        i = 0
        while len(scen) < n:
            sc = generate(seed0 + i, pool, safety=False)
            scen.append(sc)
            i += 1
    out, per = {}, {}
    for name, (kind, pol) in policies.items():
        rs, rej, dead, pause = [], [], 0, []
        for sc in scen:
            st = run_simulation(new_state(sc), rl_agent=pol or base, pacing=(kind != "nopace"))
            from logic.csp_solver import solutions
            feasible = not sc.get("family", {}).get("deadlock", False) if sc.get("generated") else sc["id"] != "S10"
            rs.append(episode_reward(st, feasible))
            rej.append(st["rejected_count"])
            dead += int(st["status"] != "resolved" and feasible)
            pause.append(sum(t["action"] == "pacing" for t in st["trace"]))
        per[name] = rs
        m, lo, hi = bootstrap_ci(rs)
        out[name] = {"mean_reward": round(m, 2), "ci95": [round(lo, 2), round(hi, 2)], "rejections": round(statistics.mean(rej), 2),
                     "failed_feasible": dead, "pauses": round(statistics.mean(pause), 2), "n": len(scen)}
    ref = "hand-written rule"
    for name in out:
        if name != ref:
            d = [a - b for a, b in zip(per[name], per[ref])]
            m, lo, hi = bootstrap_ci(d)
            out[name]["vs_hand_rule"] = {"mean": round(m, 2), "ci95": [round(lo, 2), round(hi, 2)]}
    return out


if __name__ == "__main__":
    os.environ.setdefault("LLM_BACKEND", "stub")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--episodes", type=int, default=2500)
    ap.add_argument("--rollout", action="store_true", help="fit by rollout policy improvement instead of Monte-Carlo")
    ap.add_argument("--scenarios", type=int, default=800)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--pool", default="test")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    if a.rollout:
        w = train_rollout(a.scenarios, log=print)
        save(w, meta={"method": "rollout policy improvement, common random numbers, 2 rounds", "scenarios": a.scenarios,
                      "train_pool": "train", "reward": "see strategy/pacing_linear.episode_reward"})
        print("saved", PATH.name)
    if a.train:
        w = train(a.episodes, log=print)
        save(w, meta={"episodes": a.episodes, "train_pool": "train", "reward": "see strategy/pacing_linear.episode_reward"})
        print("saved", PATH.name)
    if a.eval:
        print(json.dumps(evaluate(n=a.n, pool=a.pool), indent=1))
