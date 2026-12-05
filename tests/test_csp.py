import itertools

from logic.csp_solver import build_constraints, default_domains, required_approvals, solutions, validate_agreement

C = {"max_budget": 5000, "max_hours": 45, "min_deadline_days": 5}


def test_valid():
    ok, why = validate_agreement({"budget": 4200, "hours_per_week": 42, "deadline_days": 10}, C)
    assert ok and why == []


def test_budget_violation_blocked():
    ok, why = validate_agreement({"budget": 5800, "hours_per_week": 40, "deadline_days": 7}, C)
    assert not ok and "budget" in why[0]


def test_hours_and_deadline_blocked():
    assert not validate_agreement({"budget": 100, "hours_per_week": 50, "deadline_days": 7}, C)[0]
    assert not validate_agreement({"budget": 100, "hours_per_week": 40, "deadline_days": 3}, C)[0]


def test_missing_or_bad_data_never_crashes():
    assert not validate_agreement(None, C)[0]
    assert not validate_agreement({"budget": "a lot", "hours_per_week": 1, "deadline_days": 9}, C)[0]
    assert not validate_agreement({"budget": 1}, C)[0]


def test_team_capacity_and_task_cost_rules():
    c = {**C, "team_capacity": 3, "cost_per_moved_task": 300}
    base = {"budget": 3000, "hours_per_week": 40, "deadline_days": 7}
    assert validate_agreement({**base, "tasks_moved": 3}, c)[0]
    ok, why = validate_agreement({**base, "tasks_moved": 4}, c)
    assert not ok and "absorb" in why[0]
    ok, why = validate_agreement({**base, "budget": 500, "tasks_moved": 2}, c)
    assert not ok and "costs" in why[0]


def test_only_verified_commitments_bind():
    sc = {"commitments": [{"by": "manager", "to": "employee", "text": "shorter weeks", "verified": False,
                           "limit": {"var": "hours_per_week", "max": 38}}]}
    pol = {"max_budget": 5000, "max_hours_per_week": 45, "min_deadline_days": 5}
    ag = {"budget": 1000, "hours_per_week": 42, "deadline_days": 7}
    assert validate_agreement(ag, build_constraints(pol, sc))[0]
    sc["commitments"][0]["verified"] = True
    ok, why = validate_agreement(ag, build_constraints(pol, sc))
    assert not ok and "commitment" in why[0]


def test_approval_levels():
    c = {"approval_required_above_budget": 4000}
    assert required_approvals({"budget": 3000}, c) == ["manager"]
    assert required_approvals({"budget": 4500}, c) == ["manager", "hr_finance"]


def test_solver_matches_brute_force_and_every_solution_validates():
    c = {"max_budget": 2000, "max_hours": 40, "min_deadline_days": 5, "team_capacity": 2, "cost_per_moved_task": 300,
         "min_hours": 36}
    doms = {"budget": [0, 500, 1000, 1500, 2000], "hours_per_week": [34, 36, 38, 40],
            "deadline_days": [4, 5, 6], "tasks_moved": [0, 1, 2, 3]}
    found = {tuple(sorted(s.items())) for s in solutions(c, doms)}
    brute = set()
    for b, h, d, t in itertools.product(*doms.values()):
        a = {"budget": b, "hours_per_week": h, "deadline_days": d, "tasks_moved": t}
        if validate_agreement(a, c)[0]:
            brute.add(tuple(sorted(a.items())))
    assert found == brute and found


def test_solver_returns_nothing_when_constraints_conflict():
    c = {"max_budget": 100, "max_hours": 40, "min_deadline_days": 5, "min_budget": 500}
    assert list(solutions(c, default_domains(c))) == []
