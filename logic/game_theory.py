from __future__ import annotations

from logic.csp_solver import authority, solutions, validate_agreement

DISAGREEMENT = 4.0


def party_utility(proposal: dict, party: str, scenario: dict) -> float:
    deadline = min(float(proposal.get("deadline_days", 0)), 30)
    if party == "employee":
        cap = float(scenario["employee"].get("max_hours", 45))
        hours = float(proposal.get("hours_per_week", cap + 100))
        slack = max(0.0, cap - hours) * 0.15
        over = max(0.0, hours - cap) * 2.0
        return 10.0 + slack - over + deadline * 0.08 + float(proposal.get("tasks_moved", 0)) * 0.5
    cap = float(scenario["manager"].get("max_budget", 5000))
    budget = float(proposal.get("budget", cap + 10000))
    saving = max(0.0, cap - budget) * 0.001
    over = max(0.0, budget - cap) * 0.005
    return 10.0 + saving - over - deadline * 0.12


def minimax_score(proposal: dict, scenario: dict) -> float:
    return min(party_utility(proposal, "employee", scenario), party_utility(proposal, "manager", scenario))


def choose_proposal(options: list[dict], scenario: dict, constraints: dict) -> dict | None:
    best, best_score = None, None
    for option in options:
        if not validate_agreement(option, constraints)[0]:
            continue
        score = minimax_score(option, scenario)
        if best_score is None or score > best_score:
            best, best_score = option, score
    return best


def candidate_pool(scenario: dict, constraints: dict, size: int = 6) -> list[dict]:
    feasible = list(solutions(constraints))
    feasible.sort(key=lambda a: (-minimax_score(a, scenario), a["budget"], a["hours_per_week"]))
    best = _best_from(feasible, scenario)
    fair = [a for a in feasible if not power_fairness(a, scenario, constraints, best=best)["favours_senior"]]
    picked, seen = [], set()
    for a in fair or feasible:
        key = (a["budget"], a["hours_per_week"])
        if key not in seen:
            seen.add(key)
            picked.append(a)
        if len(picked) == size:
            break
    return picked


PARTIES = ("employee", "manager")


def _terms(offer: dict) -> tuple:
    return tuple(offer.get(k, 0) if k == "tasks_moved" else offer.get(k)
                 for k in ("budget", "hours_per_week", "deadline_days", "tasks_moved"))


def _within_known(offer: dict, known: dict | None) -> bool:
    k = known or {}
    if k.get("employee") is not None and offer.get("hours_per_week", 0) > k["employee"]:
        return False
    if k.get("manager") is not None and offer.get("budget", 0) > k["manager"]:
        return False
    return True


def next_proposal(scenario: dict, constraints: dict, rejected=(), extra=(), known=None) -> tuple[dict | None, dict]:
    seen = {_terms(r) for r in rejected}
    stages = (("party offers", list(scenario.get("options", [])) + [dict(o) for o in extra]),
              ("generated from the constraints", None))
    blocked = False
    for source, pool in stages:
        if pool is None:
            pool = candidate_pool(scenario, constraints)
        fresh = [o for o in pool if _terms(o) not in seen]
        pool = [o for o in fresh if _within_known(o, known)]
        blocked = blocked or bool(fresh and not pool)
        if not pool:
            continue
        game = bargain(pool, scenario)
        if game["agreed"]:
            info = {"source": source, "method": "backward induction", "pool": len(pool),
                    "path": [{"round": st["round"], "proposer": st["proposer"], "accepted": st["accepted"]}
                             for st in game["path"]]}
            return dict(game["agreement"]), info
        best = max(pool, key=lambda o: minimax_score(o, scenario))
        return dict(best), {"source": source, "method": "maximin (the game reached no agreement)",
                            "pool": len(pool), "path": []}
    return None, {"source": "none left", "method": "none", "pool": 0, "path": [], "blocked_by_disclosed_limits": blocked}


def _best_from(feasible: list, scenario: dict) -> dict | None:
    if not feasible:
        return None
    return {p: max(party_utility(a, p, scenario) for a in feasible) for p in PARTIES}


def best_utilities(scenario: dict, constraints: dict) -> dict | None:
    return _best_from(list(solutions(constraints)), scenario)


def regret(proposal: dict, scenario: dict, constraints: dict, best: dict | None = None) -> dict | None:
    best = best or best_utilities(scenario, constraints)
    if best is None:
        return None
    out = {}
    for p in PARTIES:
        span = best[p] - DISAGREEMENT
        out[p] = 0.0 if span <= 0 else round(min(1.0, max(0.0, (best[p] - party_utility(proposal, p, scenario)) / span)), 2)
    return out


def power_fairness(proposal: dict, scenario: dict, constraints: dict, margin: float = 0.25, best: dict | None = None) -> dict:
    senior, junior, gap = authority(scenario)
    reg = regret(proposal, scenario, constraints, best)
    if reg is None:
        return {"regret": None, "senior": senior, "rank_gap": gap, "favours_senior": None, "difference": None}
    diff = round(reg[junior] - reg[senior], 2) if senior else round(abs(reg["employee"] - reg["manager"]), 2)
    return {"regret": reg, "senior": senior, "rank_gap": gap, "difference": diff,
            "favours_senior": bool(senior) and diff > margin}


def bargain(offers: list[dict], scenario: dict, rounds: int = 3, delta: float = 0.9,
            first: str = "manager") -> dict:
    if not offers:
        return {"agreed": False, "path": [], "values": {}}
    other = {"employee": "manager", "manager": "employee"}
    u = {(i, p): party_utility(o, p, scenario) for i, o in enumerate(offers) for p in other}

    def value(rnd, proposer):
        responder = other[proposer]
        if rnd == rounds - 1:
            fallback = {proposer: DISAGREEMENT, responder: DISAGREEMENT}
            reserve = DISAGREEMENT
        else:
            nxt, _ = value(rnd + 1, responder)
            fallback = {p: delta * v for p, v in nxt.items()}
            reserve = fallback[responder]
        ok = [i for i in range(len(offers)) if u[(i, responder)] >= reserve]
        if not ok:
            return fallback, {"proposer": proposer, "offer": None, "accepted": False}
        best = max(ok, key=lambda i: (u[(i, proposer)], -i))
        if u[(best, proposer)] < fallback[proposer]:
            return fallback, {"proposer": proposer, "offer": None, "accepted": False}
        pay = {proposer: u[(best, proposer)], responder: u[(best, responder)]}
        return pay, {"proposer": proposer, "offer": best, "accepted": True}

    path, rnd, proposer = [], 0, first
    payoffs, move = value(0, proposer)
    while True:
        path.append({"round": rnd + 1, **move,
                     "terms": offers[move["offer"]] if move["offer"] is not None else None})
        if move["accepted"] or rnd == rounds - 1:
            break
        rnd, proposer = rnd + 1, other[proposer]
        _, move = value(rnd, proposer)
    agreed = path[-1]["accepted"]
    return {"agreed": agreed, "path": path, "values": payoffs,
            "agreement": path[-1]["terms"] if agreed else None}
