from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
LIBRARY_PATH = BASE / "data" / "policy_library.json"
SEE_ALSO_DECAY = 0.6
MIN_SCORE = 0.3


def load_library(policies: dict, path: Path = LIBRARY_PATH) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    clauses = {}
    for c in raw["clauses"]:
        c = dict(c)
        try:
            c["text"] = c["text"].format(**policies)
        except KeyError:
            pass
        clauses[c["id"]] = c
    return {"clauses": clauses, "precedence": raw.get("precedence", [])}


def case_signals(scenario: dict, agreement: dict | None = None, constraints: dict | None = None,
                 safety: bool = False, policies: dict | None = None, claim_report=None) -> dict:
    out = {"signal:always": 1.0}
    if scenario.get("category"):
        out[f"category:{scenario['category']}"] = 1.0
    seen_vars = set()
    for opt in list(scenario.get("options", [])) + ([agreement] if agreement else []):
        seen_vars |= {k for k in ("budget", "hours_per_week", "deadline_days", "tasks_moved") if opt.get(k)}
    for v in seen_vars:
        out[f"var:{v}"] = 0.9
    for cm in scenario.get("commitments", []):
        out["signal:commitment"] = 1.0
        if cm.get("limit"):
            out[f"var:{cm['limit']['var']}"] = max(out.get(f"var:{cm['limit']['var']}", 0), 0.9)
    if scenario.get("team_representative"):
        out["signal:team_rep"] = 1.0
    c = constraints or {}
    if c.get("authority_gap", 0) >= c.get("hr_oversight_rank_gap", float("inf")):
        out["signal:rank_gap"] = 1.0
    thr = (policies or {}).get("approval_required_above_budget", c.get("approval_required_above_budget"))
    if agreement and thr is not None and agreement.get("budget", 0) > thr:
        out["signal:budget_over_threshold"] = 1.0
    if safety or scenario.get("category") == "safety":
        out["signal:safety"] = 1.0
    if any(r.get("status") in ("contradicted", "mixed", "unverified") for r in (claim_report or [])) or \
            any(c.get("links") and any(l["relation"] == "contradicts" for l in c["links"]) for c in scenario.get("claims", [])):
        out["signal:contested_claim"] = 1.0
    return out


def retrieve(library: dict, signals: dict, top: int | None = None) -> list[dict]:
    clauses = library["clauses"]
    edges: dict[str, list] = {}
    for cid, c in clauses.items():
        for issue, w in c.get("triggers", {}).items():
            edges.setdefault(issue, []).append((cid, w, "governs"))
        for other in c.get("see_also", []):
            edges.setdefault(cid, []).append((other, SEE_ALSO_DECAY, "see_also"))
    best: dict[str, tuple] = {}
    frontier, tie = [], 0
    for n, w in signals.items():
        heapq.heappush(frontier, (-math.log(max(w, 1e-9)), tie, n, [n]))
        tie += 1
    settled = set()
    while frontier:
        cost, _, node, path = heapq.heappop(frontier)
        if node in settled:
            continue
        settled.add(node)
        if node in clauses:
            best[node] = (cost, path)
        for nxt, w, _rel in edges.get(node, []):
            if nxt in settled:
                continue
            tie += 1
            heapq.heappush(frontier, (cost - math.log(max(w, 1e-9)), tie, nxt, path + [nxt]))
    found = {cid: {"id": cid, "title": clauses[cid]["title"], "text": clauses[cid]["text"], "kind": clauses[cid]["kind"],
                   "score": round(math.exp(-cost), 3), "path": path, "enforced_by": clauses[cid].get("enforced_by"),
                   "status": "applies", "overridden_by": None}
             for cid, (cost, path) in best.items() if math.exp(-cost) >= MIN_SCORE}
    for cid in list(found):
        for other in clauses[cid].get("supersedes", []):
            if other in found and found[cid]["score"] >= 0.9:
                found[other]["status"], found[other]["overridden_by"] = "overridden", cid
    out = sorted(found.values(), key=lambda r: (-r["score"], r["id"]))
    return out[:top] if top else out


def policy_report(state: dict, agreement: dict | None = None) -> list[dict]:
    lib = load_library(state["policies"])
    sig = case_signals(state["scenario"], agreement or state.get("proposed_agreement"), state.get("org_constraints"),
                       safety=state.get("safety_flag", False), policies=state["policies"], claim_report=state.get("claim_report"))
    return retrieve(lib, sig)


def clause_for_constraint(name: str, report: list[dict]) -> str | None:
    key = "commitment" if name.startswith("commitment") else name
    if key in ("min_hours", "min_budget"):
        return None
    for r in report:
        if r["enforced_by"] == key and r["status"] == "applies":
            return r["id"]
    return None


def cite(reasons_with_names: list[tuple], report: list[dict]) -> list[dict]:
    return [{"message": m, "clause": clause_for_constraint(n, report)} for n, m in reasons_with_names]


def consistency_check(report: list[dict], agreement: dict | None, constraints: dict, required: list) -> dict:
    applies = {r["enforced_by"] for r in report if r["status"] == "applies"}
    implied = {"manager"}
    ag = agreement or {}
    if "approval:hr_finance" in applies and ag.get("budget", 0) > constraints.get("approval_required_above_budget", float("inf")):
        implied.add("hr_finance")
    if "approval:hr_oversight" in applies and constraints.get("authority_gap", 0) >= constraints.get("hr_oversight_rank_gap", float("inf")):
        implied.add("hr_oversight")
    return {"agree": implied == set(required), "from_clauses": sorted(implied), "from_csp": sorted(required)}
