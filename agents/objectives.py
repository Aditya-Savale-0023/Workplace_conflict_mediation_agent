from __future__ import annotations

import json
from pathlib import Path

from logic.game_theory import regret

_CFG = json.loads((Path(__file__).resolve().parent.parent / "data" / "role_objectives.json").read_text(encoding="utf-8"))
OTHER = {"employee": "manager", "manager": "employee"}


def weights(role, scenario):
    w = ((scenario.get("objectives") or {}).get(role)
         or (_CFG["by_category"].get(scenario.get("category"), {})).get(role)
         or _CFG["defaults"][role])
    total = sum(w.values()) or 1.0
    return {k: v / total for k, v in w.items()}


def _responsibilities(agreement, scenario):
    return agreement.get("responsibilities") or scenario.get("default_responsibilities") or []


def _owned_by(resp, role):
    return [r for r in resp if r.get("owner") in (role, "both")]


def _clip(x):
    return max(0.0, min(1.0, x))


def party_scores(role, agreement, scenario, constraints):
    ag = agreement or {}
    deadline = min(float(ag.get("deadline_days", 0)), 30.0)
    resp = _responsibilities(ag, scenario)
    reg = regret(ag, scenario, constraints)
    fair = 0.5 if reg is None else 1.0 - reg[role]
    if role == "employee":
        cap = float(scenario["employee"].get("max_hours", 45))
        hours = float(ag.get("hours_per_week", cap + 100))
        voice = _clip(0.5 * min(1, len(_owned_by(resp, "employee"))) + 0.5 * float(any(
            "review" in r.get("task", "").lower() or "plan" in r.get("task", "").lower() or r.get("owner") == "both" for r in resp)))
        lo = float(constraints.get("min_hours", 30))
        workload = 1.0 if hours <= lo else (_clip((cap - hours) / (cap - lo)) if cap > lo else 0.0)
        return {"workload": workload if hours <= cap else 0.0,
                "time_room": min(deadline, 14.0) / 14.0,
                 "fair_share": fair, "voice": voice}
    cap = float(scenario["manager"].get("max_budget", 5000))
    budget = float(ag.get("budget", cap + 10000))
    lo = float(constraints.get("min_budget", 0))
    cost = 1.0 if budget <= lo else (_clip((cap - budget) / (cap - lo)) if cap > lo else 0.0)
    return {"cost": cost if budget <= cap else 0.0,
            "speed": 1.0 - deadline / 30.0, "fair_share": fair,
            "accountability": 1.0 if _owned_by(resp, "employee") else 0.0}


def team_scores(agreement, scenario):
    ag = agreement or {}
    rep = scenario.get("team_representative") or {}
    needs = rep.get("needs") or {}
    moved = int(ag.get("tasks_moved", 0) or 0)
    cap = scenario.get("team_capacity")
    if needs.get("wants_tasks_moved"):
        relief = 1.0 if moved > 0 else 0.3
    else:
        relief = 1.0 if moved == 0 else 0.5
    if cap is not None and moved > cap:
        relief = 0.0
    runway = _clip(min(float(ag.get("deadline_days", 0)), 30.0) / (10.0 if moved else 5.0))
    resp = _responsibilities(ag, scenario)
    single = [r for r in resp if r.get("owner") in ("employee", "manager", "team", "team_representative", "hr")]
    ownership = 1.0 if single else (0.5 if resp else 0.0)
    if not needs.get("needs_named_owner"):
        ownership = max(ownership, 0.7)
    return {"relief": relief, "runway": runway, "ownership": ownership}


def weighted(role, scores, scenario):
    w = weights(role, scenario)
    return sum(w[k] * scores.get(k, 0.0) for k in w)


def weakest(role, scores, scenario):
    w = weights(role, scenario)
    return min(w, key=lambda k: scores.get(k, 0.0) * w[k] if w[k] >= 0.15 else 9.0)


def reservation(role, style, rejected_count):
    base = _CFG["reservation_base"].get(style, _CFG["reservation_base"]["flexible"])
    return max(0.15, base - _CFG["reservation_step"] * rejected_count)


def describe(role, scores, scenario):
    return {"workload": "my weekly hours", "time_room": "the time allowed", "fair_share": "how the gain is split",
            "voice": "my part in the plan", "cost": "the budget", "speed": "the delivery date",
            "accountability": "who is held to what", "relief": "the team's workload", "runway": "time for the team to absorb the change",
            "ownership": "a named owner", "equity": "equal treatment", "documentation": "written owners and dates",
            "team_impact": "the effect on the team", "exposure": "unresolved risk"}[weakest(role, scores, scenario)]
