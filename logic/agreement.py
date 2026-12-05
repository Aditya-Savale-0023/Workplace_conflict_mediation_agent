from __future__ import annotations
import re
from logic.csp_solver import required_approvals

FOLLOW_UP_DAYS = 14
TERM_KEYS = ("budget", "hours_per_week", "deadline_days", "tasks_moved")
OWNERS = ("employee", "manager", "both", "hr", "team", "team_representative")


def proposal_key(agreement):
    a = agreement or {}
    return "|".join(str(a.get(k, 0) if k == "tasks_moved" else a.get(k)) for k in TERM_KEYS)


def required_terms(proposal):
    keys = {"budget": "budget", "hours_per_week": "hours", "deadline_days": "deadline"}
    out = {keys[k]: proposal.get(k) for k in keys if proposal.get(k) is not None}
    if proposal.get("tasks_moved"):
        out["tasks"] = proposal["tasks_moved"]
    return out


def acceptance_scope(nlu, proposal):
    if not proposal or nlu.get("acceptance") != "full":
        return "none"
    terms = required_terms(proposal)
    numbers = nlu.get("numbers") or []
    values = {v for v in terms.values()}
    if any(n not in values for n in numbers):
        return "conflict"
    if nlu.get("whole_package"):
        return "whole"
    named = {name for name, v in terms.items() if v in numbers} | set(nlu.get("terms_mentioned") or [])
    if not numbers and not nlu.get("terms_mentioned"):
        return "whole"
    return "whole" if set(terms) <= named and all(v in numbers for v in terms.values()) else "partial"


def counts_as_acceptance(nlu, proposal):
    return acceptance_scope(nlu, proposal) == "whole"


def acceptance_status(state):
    key = proposal_key(state.get("proposed_agreement"))
    acc = state.get("acceptances") or {}
    accepted = [p for p in ("employee", "manager") if acc.get(p) == key]
    return accepted, [p for p in ("employee", "manager") if p not in accepted]


_LINE = re.compile(r"^\s*(employee|manager|both|hr|team[ _]representative|team)\s*[:\-\u2013]\s*(.+?)\s*$", re.I)
_DAYS = re.compile(r"(?:,|\(|\bwithin\b|\bin\b|\bby\b|\bdue\b)?\s*\(?\b(?:day\s*(\d+)|(\d+)\s*days?)\b\)?\s*$", re.I)


def parse_responsibilities(text):
    out, problems = [], []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        m = _LINE.match(line)
        if not m:
            problems.append(f"'{line.strip()}': start with an owner (employee, manager, both, hr), then a colon")
            continue
        body = m.group(2)
        d = _DAYS.search(body)
        if not d:
            problems.append(f"'{line.strip()}': add a deadline in days, for example '7 days'")
            continue
        task = body[:d.start()].strip(" ,;()-")
        if not task:
            problems.append(f"'{line.strip()}': no task given")
            continue
        out.append({"owner": m.group(1).lower().replace(" ", "_"), "task": task, "due_days": int(d.group(1) or d.group(2))})
    return out, problems


def check_responsibilities(items):
    problems = []
    for r in items:
        if not isinstance(r, dict) or r.get("owner") not in OWNERS or not str(r.get("task", "")).strip():
            problems.append(f"responsibility needs an owner and a task: {r}")
        elif not isinstance(r.get("due_days"), int) or isinstance(r.get("due_days"), bool) or r["due_days"] <= 0:
            problems.append(f"responsibility '{r.get('task')}' needs a deadline in days")
    return problems


def resolve_responsibilities(agreement, scenario):
    given = (agreement or {}).get("responsibilities")
    if isinstance(given, str):
        if not given.strip():
            given = None
        else:
            items, problems = parse_responsibilities(given)
            if not items and not problems:
                problems = ["no responsibilities could be read"]
            return items, "proposal", problems + check_responsibilities(items)
    if isinstance(given, list) and given:
        return given, "proposal", check_responsibilities(given)
    return scenario.get("default_responsibilities", []), "scenario defaults", []


def unresolved_concerns(state):
    sc, out = state["scenario"], []
    for cm in sc.get("commitments", []):
        status = cm.get("status", "confirmed" if cm.get("verified") else "unchecked")
        if status == "denied":
            out.append(f"Disputed commitment ({cm['by']} denies it): {cm['text']}")
        elif status == "unresolved":
            out.append(f"Commitment ({cm['by']} to {cm['to']}) was not confirmed after {cm.get('asks', 0)} questions: {cm['text']}")
        elif status != "confirmed":
            out.append(f"Unverified commitment ({cm['by']} to {cm['to']}): {cm['text']}")
    for row in state.get("claim_report") or []:
        if row["status"] in ("contradicted", "mixed", "unverified"):
            out.append(f"Claim by {row['by']} is {row['status']}: {row['claim']}")
    return out


def build_final_agreement(state, approvals=None):
    sc = state["scenario"]
    ag = state.get("proposed_agreement") or {}
    constraints = state["org_constraints"]
    terms = {k: ag.get(k) for k in TERM_KEYS if ag.get(k) is not None}
    checks = state.get("constraint_checks", [])
    rejected = [c for c in checks if not c["valid"]]
    basis = []
    for row in state.get("claim_report") or []:
        if row["status"] == "supported":
            basis.append(f"Supported by records: {row['claim']} ({row['by']})")
    for cm in sc.get("commitments", []):
        if cm.get("verified"):
            basis.append(f"Verified earlier commitment honoured: {cm['text']}")
    if rejected:
        why = "; ".join(r for c in rejected for r in c["reasons"])
        basis.append(f"{len(rejected)} earlier proposal(s) were rejected: {why}")
    if checks and checks[-1]["valid"]:
        basis.append("The final terms passed every policy constraint and the fairness check.")
    needed = required_approvals(ag, constraints)
    from logic.policy_search import consistency_check
    report = state.get("policy_report") or []
    policy_basis = [{"id": r["id"], "title": r["title"], "enforced_by": r["enforced_by"]}
                    for r in report if r["status"] == "applies" and r["kind"] != "guideline" and r["score"] >= 0.5]
    accepted, missing = acceptance_status(state)
    resp, source, resp_problems = resolve_responsibilities(ag, sc)
    return {
        "scenario": sc["id"],
        "title": sc["title"],
        "terms": terms,
        "summary": ag.get("note", ""),
        "responsibilities": resp,
        "responsibilities_source": source,
        "responsibility_problems": resp_problems,
        "follow_up": {"review_in_days": FOLLOW_UP_DAYS,
                      "conditions": ["Either party can ask for an earlier review if the agreed hours or dates slip.",
                                     "Any change to the terms goes through the same policy check and approvals."]},
        "accepted_by": accepted,
        "acceptance_missing": missing,
        "approvals_required": needed,
        "approvals_recorded": list(approvals or []),
        "approvals_pending": [a for a in needed if a not in (approvals or [])],
        "basis": basis,
        "policy_basis": policy_basis,
        "policy_consistency": consistency_check(report, ag, constraints, needed) if report else None,
        "unresolved": unresolved_concerns(state),
    }


def render_agreement(doc):
    t = doc["terms"]
    lines = [f"AGREEMENT - {doc['scenario']}: {doc['title']}"]
    if doc["summary"]:
        lines.append(f"Summary: {doc['summary']}")
    lines.append("Terms: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in t.items()))
    lines.append("Accepted by: " + (", ".join(doc["accepted_by"]) or "nobody")
                 + ("; still missing: " + ", ".join(doc["acceptance_missing"]) if doc["acceptance_missing"] else ""))
    lines.append(f"Responsibilities ({doc['responsibilities_source']}):")
    for r in doc["responsibilities"]:
        lines.append(f"  - {r['owner']}: {r['task']} (within {r['due_days']} days)")
    fu = doc["follow_up"]
    lines.append(f"Follow-up: review after {fu['review_in_days']} days. " + " ".join(fu["conditions"]))
    lines.append("Approvals required: " + ", ".join(doc["approvals_required"]) +
                 "; recorded: " + (", ".join(doc["approvals_recorded"]) or "none") +
                 "; pending: " + (", ".join(doc["approvals_pending"]) or "none"))
    lines.append("Reasoning:")
    lines += [f"  - {b}" for b in doc["basis"]] or ["  - (none recorded)"]
    if doc.get("policy_basis"):
        lines.append("Policies that govern these terms (retrieved from the policy library):")
        lines += [f"  - {p['id']} {p['title']}" + (f" [checked by {p['enforced_by']}]" if p["enforced_by"] else " [advisory]")
                  for p in doc["policy_basis"]]
    lines.append("Not settled by this agreement:")
    lines += [f"  - {u}" for u in doc["unresolved"]] or ["  - nothing outstanding"]
    return "\n".join(lines)
