MAX_ASKS = 2
STATUSES = ("unchecked", "confirmed", "denied", "unresolved")


def init_statuses(scenario):
    for cm in scenario.get("commitments", []):
        cm.setdefault("status", "confirmed" if cm.get("verified") else "unchecked")
        cm.setdefault("asks", 0)
    return scenario


def unchecked(state):
    return [(i, cm) for i, cm in enumerate(state["scenario"].get("commitments", []))
            if cm.get("status", "unchecked" if not cm.get("verified") else "confirmed") == "unchecked"]


def next_unchecked(state):
    pending = unchecked(state)
    return pending[0] if pending else (None, None)


def record_check(state, index, outcome):
    if outcome not in STATUSES[1:]:
        raise ValueError(f"outcome must be one of {STATUSES[1:]}")
    cm = state["scenario"]["commitments"][index]
    cm["status"] = outcome
    cm["verified"] = outcome == "confirmed"
    return cm


def record_evasion(state, index):
    cm = state["scenario"]["commitments"][index]
    cm["asks"] = cm.get("asks", 0) + 1
    if cm["asks"] >= MAX_ASKS:
        cm["status"] = "unresolved"
    return cm


def summary(state):
    return [{"by": cm["by"], "to": cm["to"], "text": cm["text"],
             "status": cm.get("status", "confirmed" if cm.get("verified") else "unchecked")}
            for cm in state["scenario"].get("commitments", [])]
