from __future__ import annotations

VARS = ("budget", "hours_per_week", "deadline_days", "tasks_moved")
REQUIRED = ("budget", "hours_per_week", "deadline_days")


def authority(scenario: dict) -> tuple:
    rank = scenario.get("authority_rank") or {}
    e, m = rank.get("employee", 0), rank.get("manager", 0)
    if e == m:
        return None, None, 0
    return ("manager", "employee", m - e) if m > e else ("employee", "manager", e - m)


def build_constraints(policies: dict, scenario: dict | None = None) -> dict:
    c = {
        "max_budget": policies["max_budget"],
        "max_hours": policies["max_hours_per_week"],
        "min_deadline_days": policies["min_deadline_days"],
        "approval_required_above_budget": policies.get("approval_required_above_budget", float("inf")),
        "cost_per_moved_task": policies.get("cost_per_moved_task", 0),
        "hr_oversight_rank_gap": policies.get("hr_oversight_rank_gap", float("inf")),
    }
    if scenario:
        c["authority_gap"] = authority(scenario)[2]
        if "team_capacity" in scenario:
            c["team_capacity"] = scenario["team_capacity"]
        needs = scenario.get("work_needs", {})
        c.update({k: needs[k] for k in ("min_hours", "min_budget") if k in needs})
        c["min_deadline_days"] = max(c["min_deadline_days"], needs.get("min_deadline_days", 0))
        c["commitments"] = [cm for cm in scenario.get("commitments", [])
                            if cm.get("verified") and cm.get("limit")]
    return c


def _constraint_list(c):
    out = [
        ("budget_cap", ("budget",), lambda b: 0 <= b <= c.get("max_budget", float("inf")),
         lambda a: f"budget {a['budget']} exceeds the limit of {c.get('max_budget')}"),
        ("workload_cap", ("hours_per_week",), lambda h: 0 <= h <= c.get("max_hours", float("inf")),
         lambda a: f"{a['hours_per_week']} hours per week exceeds the limit of {c.get('max_hours')}"),
        ("min_deadline", ("deadline_days",), lambda d: d >= c.get("min_deadline_days", 0),
         lambda a: f"a deadline of {a['deadline_days']} days is below the minimum of {c.get('min_deadline_days')}"),
    ]
    if "min_hours" in c:
        out.append(("min_hours", ("hours_per_week",), lambda h: h >= c["min_hours"],
                    lambda a: f"{a['hours_per_week']} hours per week is below the {c['min_hours']} the work needs"))
    if "min_budget" in c:
        out.append(("min_budget", ("budget",), lambda b: b >= c["min_budget"],
                    lambda a: f"budget {a['budget']} is below the {c['min_budget']} the work needs"))
    if "team_capacity" in c:
        out.append(("team_capacity", ("tasks_moved",), lambda t: 0 <= t <= c["team_capacity"],
                    lambda a: f"{a['tasks_moved']} tasks moved exceeds what the team can absorb ({c['team_capacity']})"))
    if c.get("cost_per_moved_task"):
        k = c["cost_per_moved_task"]
        out.append(("task_cost", ("budget", "tasks_moved"), lambda b, t: b >= t * k,
                    lambda a: f"moving {a['tasks_moved']} tasks costs {a['tasks_moved'] * k}, more than the budget {a['budget']}"))
    for i, cm in enumerate(c.get("commitments", [])):
        var, limit = cm["limit"]["var"], cm["limit"]["max"]
        out.append((f"commitment:{i}", (var,), (lambda v, lim=limit: v <= lim),
                    (lambda a, var=var, limit=limit, cm=cm:
                     f"{var} {a[var]} breaks the verified commitment '{cm['text']}' (max {limit})")))
    return out


def _complete(agreement):
    if not isinstance(agreement, dict):
        return None
    a = dict(agreement)
    a.setdefault("tasks_moved", 0)
    for k in VARS:
        if isinstance(a.get(k), bool) or not isinstance(a.get(k), (int, float)):
            return None
    return a


def violations(agreement, constraints):
    if not agreement:
        return [("proposal", "no agreement proposed")]
    a = _complete(agreement)
    if a is None:
        bad = [k for k in REQUIRED if not isinstance(agreement.get(k), (int, float)) or isinstance(agreement.get(k), bool)]
        return [("malformed", f"{k} is missing or not a number") for k in (bad or REQUIRED)]
    return [(name, msg(a)) for name, vs, pred, msg in _constraint_list(constraints or {})
            if not pred(*(a[v] for v in vs))]


def validate_agreement(agreement, constraints):
    found = violations(agreement, constraints)
    return not found, [m for _, m in found]


def required_approvals(agreement, constraints):
    needed = ["manager"]
    if (agreement or {}).get("budget", 0) > constraints.get("approval_required_above_budget", float("inf")):
        needed.append("hr_finance")
    if constraints.get("authority_gap", 0) >= constraints.get("hr_oversight_rank_gap", float("inf")):
        needed.append("hr_oversight")
    return needed


def default_domains(c, budget_step=500, hours_step=2):
    return {
        "budget": list(range(0, int(c.get("max_budget", 5000)) + 1, budget_step)),
        "hours_per_week": list(range(int(c.get("min_hours", 30)), int(c.get("max_hours", 45)) + 1, hours_step)),
        "deadline_days": list(range(int(c.get("min_deadline_days", 1)), 31)),
        "tasks_moved": list(range(0, int(c.get("team_capacity", 0)) + 1)),
    }


def solutions(constraints, domains=None, limit=None):
    cons = _constraint_list(constraints)
    doms = {k: list(v) for k, v in (domains or default_domains(constraints)).items()}
    for _, vs, pred, _ in cons:
        if len(vs) == 1:
            doms[vs[0]] = [x for x in doms[vs[0]] if pred(x)]
    binary = [(vs, pred) for _, vs, pred, _ in cons if len(vs) == 2]
    count = 0

    def consistent(assign):
        return all(pred(*(assign[v] for v in vs)) for vs, pred in binary if all(v in assign for v in vs))

    def forward(assign, remaining):
        pruned = {}
        for vs, pred in binary:
            unset = [v for v in vs if v not in assign]
            if len(unset) != 1 or unset[0] not in remaining:
                continue
            u = unset[0]
            keep = [x for x in pruned.get(u, remaining[u])
                    if pred(*((x if v == u else assign[v]) for v in vs))]
            pruned[u] = keep
        return pruned

    def search(assign, remaining):
        nonlocal count
        if limit is not None and count >= limit:
            return
        if not remaining:
            count += 1
            yield dict(assign)
            return
        var = min(remaining, key=lambda k: len(remaining[k]))
        rest = {k: v for k, v in remaining.items() if k != var}
        for value in remaining[var]:
            assign[var] = value
            if consistent(assign):
                pr = forward(assign, rest)
                if all(pr.values()):
                    yield from search(assign, {**rest, **pr})
            del assign[var]

    if all(doms.values()):
        yield from search({}, doms)
