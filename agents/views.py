from __future__ import annotations

PARTIES = ("employee", "manager")
OTHER = {"employee": "manager", "manager": "employee"}
LIMIT = {"employee": "max_hours", "manager": "max_budget"}
PRIVATE_FIELDS = ("private_info", "hidden_goal")


def _joint(transcript):
    return [m for m in transcript
            if not str(m.get("action", "")).startswith("private_interview")
            and not (m.get("action") == "pacing" and m.get("role") in PARTIES)]


def view_for(role, state):
    sc = state["scenario"]
    public = {"title": sc["title"], "category": sc.get("category"),
              "policy": {k: v for k, v in state["org_constraints"].items() if k != "commitments"},
              "transcript": [{"role": m["role"], "text": m["text"]} for m in _joint(state.get("transcript", []))[-12:]],
              "proposal": state.get("proposed_agreement")}
    if role in PARTIES:
        other = OTHER[role]
        seen_other = {"name": sc[other]["name"], "position": sc[other]["position"]}
        disclosed = (state.get("disclosed") or {}).get(other)
        if disclosed is not None:
            seen_other[LIMIT[other]] = disclosed
        return {**public, "role": role, "me": dict(sc[role]), "other": seen_other,
                "style": (sc.get("style") or {}).get(role, "flexible"),
                "my_trust": state.get("trust_scores", {}).get(role), "rejected_count": state.get("rejected_count", 0),
                "rejected": list(state.get("rejected_proposals", []))}
    if role == "team_representative":
        rep = sc.get("team_representative") or {}
        return {**public, "role": role, "me": dict(rep), "team_capacity": sc.get("team_capacity"),
                "parties": {p: sc[p]["name"] for p in PARTIES}}
    if role == "hr":
        return {**public, "role": role, "safety_flag": bool(state.get("safety_flag")),
                "authority_rank": dict(sc.get("authority_rank") or {}), "claims": state.get("claim_report"),
                "commitments": [{"by": c["by"], "text": c["text"], "status": c.get("status")} for c in sc.get("commitments", [])],
                "parties": {p: sc[p]["name"] for p in PARTIES}}
    raise ValueError(f"no view for {role}")


def private_text_of(role, state):
    sc = state["scenario"]
    return [str(sc[role][f]) for f in PRIVATE_FIELDS if f in sc[role]]
