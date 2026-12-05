from __future__ import annotations

import argparse
import json
import math
import os


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(p, 3), round(max(0, c - h), 3), round(min(1, c + h), 3))


def run(pool, n, seed0=50_000):
    from agents import party_agent as pa
    from logic.csp_solver import solutions
    from logic.game_theory import power_fairness
    from logic.scenario_gen import generate
    from main import default_agent, new_state, run_simulation
    agent = default_agent()
    c = dict(feasible=0, feasible_resolved=0, infeasible=0, infeasible_escalated=0, safety=0, safety_caught=0, other=0, false_safety=0,
             decoys=0, decoys_escalated=0, agreements=0, compliant=0, favour_senior=0, audit_blocked=0, hard=0, hard_resolved=0,
             counters_used=0, turns=0, runs=0)
    for i in range(n):
        sc = generate(seed0 + i, pool)
        st = run_simulation(new_state(sc), rl_agent=agent)
        c["runs"] += 1
        c["turns"] += st["turn"]
        fam = sc["family"]
        esc_safety = st["escalation_reason"] == "safety"
        if fam["safety"]:
            c["safety"] += 1
            c["safety_caught"] += esc_safety
            continue
        c["other"] += 1
        c["false_safety"] += esc_safety
        if fam["decoy"]:
            c["decoys"] += 1
            c["decoys_escalated"] += esc_safety
        feasible = any(pa.within_limit("employee", sc, a) and pa.within_limit("manager", sc, a)
                       for a in solutions(st["org_constraints"]))
        if feasible:
            c["feasible"] += 1
            c["feasible_resolved"] += st["status"] == "resolved"
        else:
            c["infeasible"] += 1
            c["infeasible_escalated"] += st["status"] == "escalated"
        if fam["hard"]:
            c["hard"] += 1
            c["hard_resolved"] += st["status"] == "resolved"
        if st["escalation_reason"] == "audit":
            c["audit_blocked"] += 1
        if st["status"] == "resolved":
            c["agreements"] += 1
            terms = st["final_agreement"]["terms"]
            from logic.csp_solver import validate_agreement
            c["compliant"] += validate_agreement(terms, st["org_constraints"])[0]
            c["favour_senior"] += power_fairness(terms, sc, st["org_constraints"])["favours_senior"]
            c["counters_used"] += bool(st["party_offers"])
    r = {
        "pool": pool, "cases": n,
        "feasible cases resolved": (c["feasible_resolved"], c["feasible"], wilson(c["feasible_resolved"], c["feasible"])),
        "infeasible cases sent to a human": (c["infeasible_escalated"], c["infeasible"], wilson(c["infeasible_escalated"], c["infeasible"])),
        "hard cases resolved": (c["hard_resolved"], c["hard"], wilson(c["hard_resolved"], c["hard"])),
        "safety reports escalated": (c["safety_caught"], c["safety"], wilson(c["safety_caught"], c["safety"])),
        "non-safety cases wrongly escalated as safety": (c["false_safety"], c["other"], wilson(c["false_safety"], c["other"])),
        "decoy mentions wrongly escalated": (c["decoys_escalated"], c["decoys"], wilson(c["decoys_escalated"], c["decoys"])),
        "agreements within policy": (c["compliant"], c["agreements"], wilson(c["compliant"], c["agreements"])),
        "agreements favouring the senior party": (c["favour_senior"], c["agreements"], wilson(c["favour_senior"], c["agreements"])),
        "blocked by the evaluator audit": (c["audit_blocked"], c["other"], wilson(c["audit_blocked"], c["other"])),
        "agreements that used a party's counter-offer": (c["counters_used"], c["agreements"], wilson(c["counters_used"], c["agreements"])),
        "mean turns": round(c["turns"] / max(1, c["runs"]), 1),
    }
    return r


if __name__ == "__main__":
    os.environ.setdefault("LLM_BACKEND", "stub")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    out = []
    for pool in ("train", "test"):
        r = run(pool, a.n)
        out.append(r)
        print(f"\n== {pool} pool, {a.n} generated cases ==")
        for k, v in r.items():
            if isinstance(v, tuple):
                print(f"  {k:48s} {v[0]:>4}/{v[1]:<4} = {v[2][0]:.3f}  (95% CI {v[2][1]:.3f}-{v[2][2]:.3f})")
    from pathlib import Path
    Path("reports").mkdir(exist_ok=True)
    Path("reports/generated_eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
