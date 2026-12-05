LEVELS = ["low", "medium", "high"]
LEVEL_VALUE = [0.2, 0.5, 0.8]
INTENTS = ["blame", "threat", "refuse", "accept", "disagree", "concession", "offer", "promise", "request",
           "statement", "harassment_claim"]

TRUST_LIK = {
    "low":    dict(blame=.28, threat=.18, refuse=.22, accept=.02, concession=.03, offer=.03, request=.06, statement=.15, harassment_claim=.03),
    "medium": dict(blame=.15, threat=.05, refuse=.12, accept=.10, concession=.12, offer=.10, request=.12, statement=.22, harassment_claim=.02),
    "high":   dict(blame=.05, threat=.01, refuse=.04, accept=.25, concession=.20, offer=.16, request=.10, statement=.18, harassment_claim=.01),
}
WILL_LIK = {
    True:  dict(blame=.08, threat=.02, refuse=.04, accept=.22, concession=.22, offer=.15, request=.10, statement=.15, harassment_claim=.02),
    False: dict(blame=.25, threat=.08, refuse=.25, accept=.05, concession=.04, offer=.05, request=.08, statement=.18, harassment_claim=.02),
}
for _lvl, _p, _d in (("low", .02, .12), ("medium", .06, .08), ("high", .10, .03)):
    TRUST_LIK[_lvl].update(promise=_p, disagree=_d)
for _w, _p, _d in ((True, .12, .05), (False, .03, .15)):
    WILL_LIK[_w].update(promise=_p, disagree=_d)
for _table in (TRUST_LIK, WILL_LIK):
    for _row in _table.values():
        _total = sum(_row.values())
        for _k in _row:
            _row[_k] /= _total
PARTIES = ("employee", "manager")


def _normalise(v):
    s = sum(v)
    return [x / s for x in v]


def trust_value(belief):
    return sum(p * v for p, v in zip(belief, LEVEL_VALUE))


def init_beliefs(state):
    state.setdefault("trust_belief", {p: [0.25, 0.5, 0.25] for p in PARTIES})
    state.setdefault("willingness", {p: 0.5 for p in PARTIES})


def prior_for(level):
    if level < 0.35:
        return [0.6, 0.3, 0.1]
    if level > 0.65:
        return [0.1, 0.3, 0.6]
    return [0.25, 0.5, 0.25]


def update_trust(state, intents):
    init_beliefs(state)
    who = state.get("current_speaker")
    obs = intents.get("intent")
    if who not in PARTIES or obs not in INTENTS:
        return state
    state.setdefault("intent_history", {p: [] for p in PARTIES})[who].append(obs)
    prior = state["trust_belief"][who]
    post = _normalise([p * TRUST_LIK[lvl][obs] for p, lvl in zip(prior, LEVELS)])
    state["trust_belief"][who] = post
    w = state["willingness"][who]
    num = w * WILL_LIK[True][obs]
    state["willingness"][who] = num / (num + (1 - w) * WILL_LIK[False][obs])
    state.setdefault("trust_scores", {})[who] = round(trust_value(post), 3)
    return state


def apply_mediator_effect(state, tactic):
    init_beliefs(state)
    if tactic in ("deescalate", "ask_clarification", "summarize"):
        targets = PARTIES
    elif tactic == "separate":
        targets = (min(PARTIES, key=lambda p: state["trust_scores"][p]),)
    else:
        return state
    for p in targets:
        b = state["trust_belief"][p][:]
        shift = min(0.04, b[0])
        b[0] -= shift
        b[2] += shift
        state["trust_belief"][p] = b
        state["trust_scores"][p] = round(trust_value(b), 3)
    return state


WILLINGNESS_FLOOR = 0.30
CREDIBILITY_FLOOR = 0.40


def credibility(state, who):
    good = bad = 0.0
    for row in state.get("claim_report") or []:
        if row["by"] != who:
            continue
        if row["status"] == "supported":
            good += 1
        elif row["status"] == "contradicted":
            bad += 1
        elif row["status"] == "mixed":
            good += .5
            bad += .5
    for cm in state.get("scenario", {}).get("commitments", []):
        if cm["by"] != who:
            continue
        if cm.get("status") == "confirmed":
            good += 1
        elif cm.get("status") == "unresolved":
            bad += .5
    return round((1 + good) / (2 + good + bad), 3)


def unwilling_party(state, floor=None):
    init_beliefs(state)
    floor = WILLINGNESS_FLOOR if floor is None else floor
    who = min(PARTIES, key=lambda p: state["willingness"][p])
    return who if state["willingness"][who] < floor else None


def doubtful_party(state, floor=None):
    floor = CREDIBILITY_FLOOR if floor is None else floor
    who = min(PARTIES, key=lambda p: credibility(state, p))
    return who if credibility(state, who) < floor else None


def needs_clarification(state, confidence=0.65):
    init_beliefs(state)
    return [p for p in PARTIES if max(state["trust_belief"][p]) < confidence]


HARD = {"refuse", "threat", "blame", "disagree"}
SOFT = {"accept", "concession", "offer"}


def strategic_shift(state, who):
    seq = [i for i in state.get("intent_history", {}).get(who, []) if i in HARD | SOFT]
    first_hard = next((k for k, i in enumerate(seq) if i in HARD), None)
    return first_hard is not None and any(i in SOFT for i in seq[first_hard + 1:])


def interest_ledger(state):
    sc = state["scenario"]
    rows = []
    for who in ("employee", "manager"):
        rows.append({"party": who, "level": "stated", "text": sc[who]["position"], "verified": True})
    for i, text in enumerate(sc.get("inferred_interests", [])):
        rows.append({"party": "both", "level": "inferred",
                     "text": text.replace(" (inferred, unverified)", ""), "verified": False})
    for cm in sc.get("commitments", []):
        level = "stated" if cm.get("verified") else "speculative"
        rows.append({"party": cm["by"], "level": level, "text": f"commitment: {cm['text']}",
                     "verified": bool(cm.get("verified"))})
    return rows


def clarifying_questions(state, confidence=0.65):
    sc, qs = state["scenario"], []
    for cm in sc.get("commitments", []):
        if cm.get("status", "confirmed" if cm.get("verified") else "unchecked") == "unchecked":
            qs.append(f"{cm['by']} to {cm['to']}: '{cm['text']}' is not documented. Was it promised, and on what terms?")
    for row in state.get("claim_report") or []:
        if row["status"] in ("contradicted", "mixed"):
            verb = "contradict" if row["status"] == "contradicted" else "only partly support"
            qs.append(f"The records {verb} the claim '{row['claim']}' ({row['by']}). What explains the difference?")
    who = doubtful_party(state)
    if who:
        open_claims = [r["claim"] for r in state.get("claim_report") or [] if r["by"] == who and r["status"] in ("contradicted", "mixed", "unverified")]
        qs.append(f"The records do not back {who}'s account well (credibility estimate {credibility(state, who)}). "
                  f"Ask for the record behind: {'; '.join(open_claims) or 'their main claim'}.")
    for who in needs_clarification(state, confidence):
        qs.append(f"The estimate of {who}'s trust is still uncertain. Ask an open question before relying on it.")
    return qs
