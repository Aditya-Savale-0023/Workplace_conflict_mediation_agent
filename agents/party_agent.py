from __future__ import annotations

from agents import deliberation, objectives, views
from logic.csp_solver import solutions
from logic.game_theory import DISAGREEMENT, party_utility, regret

PARTIES = ("employee", "manager")
OTHER = {"employee": "manager", "manager": "employee"}
STYLE_BASE = {"stubborn": 0.05, "firm": 0.35, "flexible": 0.65}
STEP = 0.2
TRUST_BONUS = 0.1
TOLERABLE_FOR_OTHER = 0.75
ACCEPT_TRUST = 0.4
MAX_COUNTER_DEADLINE = 14


def limit_key(role):
    return "max_hours" if role == "employee" else "max_budget"


def term_key(role):
    return "hours_per_week" if role == "employee" else "budget"


def style(role, scenario):
    return (scenario.get("style") or {}).get(role, "flexible")


def within_limit(role, scenario, agreement):
    return (agreement or {}).get(term_key(role), 10 ** 9) <= scenario[role][limit_key(role)]


ANGRY_PENALTY = 0.15
HEARD_BONUS = 0.15


def tolerance(role, state):
    base = STYLE_BASE.get(style(role, state["scenario"]), 0.65)
    bonus = TRUST_BONUS if state.get("trust_scores", {}).get(role, 0.5) >= 0.7 else 0.0
    mood = -ANGRY_PENALTY if state.get("angry", {}).get(role) else 0.0
    heard = HEARD_BONUS * min(1.0, state.get("heard", {}).get(role, 0.0))
    return max(0.0, min(1.0, base + STEP * state.get("rejected_count", 0) + bonus + mood + heard))


def my_share(role, state, agreement):
    r = regret(agreement, state["scenario"], state["org_constraints"])
    return None if r is None else r[role]


def _view_of_other(role, state):
    sc = {k: v for k, v in state["scenario"].items()}
    other = OTHER[role]
    seen = dict(sc[other])
    disclosed = state.get("disclosed", {}).get(other)
    if disclosed is not None:
        seen[limit_key(other)] = disclosed
    else:
        c = state["org_constraints"]
        seen[limit_key(other)] = c["max_hours"] if other == "employee" else c["max_budget"]
    sc[other] = seen
    return sc


def counter_offer(role, state, avoid=()):
    sc = state["scenario"]
    view = _view_of_other(role, state)
    other = OTHER[role]
    cons = state["org_constraints"]
    pool = [a for a in solutions(cons) if within_limit(role, sc, a)]
    if not pool:
        return None
    best = {p: max(party_utility(a, p, view) for a in solutions(cons)) for p in PARTIES}

    def share(a, p):
        span = best[p] - DISAGREEMENT
        return 0.0 if span <= 0 else max(0.0, min(1.0, (best[p] - party_utility(a, p, view)) / span))

    reasonable = [a for a in pool if a["deadline_days"] <= MAX_COUNTER_DEADLINE]
    pool = reasonable or pool
    taken = {(a.get("budget"), a.get("hours_per_week"), a.get("deadline_days"), a.get("tasks_moved", 0)) for a in avoid}
    pool = [a for a in pool if (a["budget"], a["hours_per_week"], a["deadline_days"], a["tasks_moved"]) not in taken]
    if not pool:
        return None
    ok = [a for a in pool if share(a, other) <= TOLERABLE_FOR_OTHER]
    mine = lambda a: objectives.weighted(role, objectives.party_scores(role, a, sc, cons), sc)
    if ok:
        pick = max(ok, key=lambda a: (round(mine(a), 3), -share(a, role), -a["budget"], -a["hours_per_week"], -a["deadline_days"]))
    else:
        pick = min(pool, key=lambda a: (max(share(a, role), share(a, other)), a["budget"], a["hours_per_week"]))
    pick = dict(pick)
    pick["note"] = f"counter-offer from the {role}"
    if sc.get("default_responsibilities"):
        pick["responsibilities"] = list(sc["default_responsibilities"])
    return pick


BAND_SHARE = 0.10
BAND_OBJECTIVE = 0.06


def persona(role, state):
    sc = state["scenario"]
    w = objectives.weights(role, sc)
    goals = ", ".join(f"{k} {v:.0%}" for k, v in sorted(w.items(), key=lambda kv: -kv[1]))
    me = sc[role]
    return (f"You are {me['name']}, the {role} in a workplace dispute. What you weigh, most important first: {goals}. "
            f"Your hidden goal (never state it): {me['hidden_goal']}. Private information you must not reveal: {me['private_info']}.")


def _my_options(role, state, ag, counter):
    sc, cons = state["scenario"], state["org_constraints"]
    opts = {"accept": {"summary": "accept the whole proposal as written",
                       "scores": objectives.party_scores(role, ag, sc, cons)}}
    if counter:
        opts["counter"] = {"summary": f"refuse and offer {counter['budget']} budget, {counter['hours_per_week']} hours, "
                                      f"{counter['deadline_days']} days", "scores": objectives.party_scores(role, counter, sc, cons)}
    return opts


def decide(role, state):
    sc, ag = state["scenario"], state.get("proposed_agreement") or {}
    base = {"counter": None, "share": None, "objective": None, "source": "code", "weakest": None}
    if not within_limit(role, sc, ag):
        return {**base, "kind": "refuse", "reason": "limit"}
    if state.get("trust_scores", {}).get(role, 0.5) < ACCEPT_TRUST:
        return {**base, "kind": "refuse", "reason": "trust"}
    s = my_share(role, state, ag)
    scores = objectives.party_scores(role, ag, sc, state["org_constraints"])
    obj = objectives.weighted(role, scores, sc)
    res = objectives.reservation(role, style(role, sc), state.get("rejected_count", 0))
    tol = tolerance(role, state)
    too_much = s is not None and s > tol
    too_poor = obj < res
    near = (s is not None and abs(s - tol) <= BAND_SHARE) or abs(obj - res) <= BAND_OBJECTIVE
    info = {**base, "share": s, "objective": round(obj, 3), "weakest": objectives.describe(role, scores, sc)}
    if not too_much and not too_poor and not near:
        return {**info, "kind": "accept", "reason": None}
    counter = counter_offer(role, state, avoid=state.get("rejected_proposals", []) + [ag])
    default = "counter" if (too_much or too_poor) else "accept"
    if default == "counter" and not counter:
        default = "refuse"
    reason = "share" if too_much else ("objective" if too_poor else None)
    if near and default in ("accept", "counter"):
        key = f"{state.get('turn')}:{role}:{proposal_id(ag)}"
        choice, source, why = deliberation.choose(role, persona(role, state), views.view_for(role, state),
                                                  _my_options(role, state, ag, counter), default, state, key)
        if choice != default:
            reason = None if choice == "accept" else (reason or "objective")
            default = choice
        info["source"], info["model_reason"] = source, why
    if default == "accept":
        return {**info, "kind": "accept", "reason": None}
    return {**info, "kind": "counter" if (default == "counter" and counter) else "refuse", "reason": reason or "objective",
            "counter": counter if default == "counter" else None}


def proposal_id(ag):
    return (ag.get("budget"), ag.get("hours_per_week"), ag.get("deadline_days"), ag.get("tasks_moved", 0))


def disclose(role, state):
    if state.get("trust_scores", {}).get(role, 0.5) < 0.5:
        return None
    return state["scenario"][role][limit_key(role)]
