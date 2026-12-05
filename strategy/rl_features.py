from __future__ import annotations

import math

from logic.csp_solver import solutions
from strategy.bayes_trust import credibility
from strategy.rl_policy import HARD_INTENTS, is_hostile, open_issue

PARTIES = ("employee", "manager")
NAMES = ["bias", "min_trust", "trust_gap", "min_willing", "min_cred", "unsupported", "hostile_last", "angry_share",
         "min_heard", "sentiment", "hardline_share", "open_commitment", "authority_gap", "team_rep", "rejected",
         "pauses", "disclosed", "counters", "room", "room_known", "other_unknown", "angry_x_unheard"]
DIM = len(NAMES)
_ROOM_CACHE: dict = {}


def _room(state):
    c = state["org_constraints"]
    key = (id(c), tuple(sorted((k, v) for k, v in (state.get("disclosed") or {}).items() if v is not None)))
    if key not in _ROOM_CACHE:
        if len(_ROOM_CACHE) > 4000:
            _ROOM_CACHE.clear()
        sols = list(solutions(c))
        d = state.get("disclosed") or {}
        fit = [a for a in sols if (d.get("employee") is None or a["hours_per_week"] <= d["employee"])
               and (d.get("manager") is None or a["budget"] <= d["manager"])]
        _ROOM_CACHE[key] = (len(sols), len(fit))
    return _ROOM_CACHE[key]


def features(state):
    sc = state["scenario"]
    trust = state.get("trust_scores", {})
    t = [trust.get(p, 0.5) for p in PARTIES]
    will = [state.get("willingness", {}).get(p, 0.5) for p in PARTIES]
    cred = [credibility(state, p) for p in PARTIES]
    claims = state.get("claim_report") or []
    unsupported = (sum(r.get("status") != "supported" for r in claims) / len(claims)) if claims else 0.5
    msgs = [i for i in state.get("extracted_intents", []) if i.get("speaker") in PARTIES][-6:]
    sent = sum(i.get("sentiment", 0.0) for i in msgs) / len(msgs) if msgs else 0.0
    hard = sum(i.get("intent") in HARD_INTENTS for i in msgs) / 6
    angry = state.get("angry", {})
    heard = [min(1.0, state.get("heard", {}).get(p, 0.0)) for p in PARTIES]
    n_all, n_fit = _room(state)
    disclosed = {p: v for p, v in (state.get("disclosed") or {}).items() if v is not None}
    rank = sc.get("authority_rank") or {}
    gap = abs(rank.get("manager", 1) - rank.get("employee", 1)) / 4
    angry_unheard = sum(1.0 for p, h in zip(PARTIES, heard) if angry.get(p) and h < 1.0) / 2
    v = [1.0, min(t), abs(t[0] - t[1]), min(will), min(cred), unsupported, float(is_hostile(state)),
         sum(bool(angry.get(p)) for p in PARTIES) / 2, min(heard), (sent + 1) / 2, hard,
         float(open_issue(state)), min(1.0, gap), float(bool(sc.get("team_representative"))),
         min(state.get("rejected_count", 0), 4) / 4, min(state.get("pacing_steps", 0), 3) / 3,
         len(disclosed) / 2, min(len(state.get("party_offers", [])), 3) / 3,
         min(1.0, math.log1p(n_all) / math.log1p(2000)), (n_fit / n_all) if n_all else 0.0,
         float(len(disclosed) < 2), angry_unheard * (1 - min(heard))]
    return v
