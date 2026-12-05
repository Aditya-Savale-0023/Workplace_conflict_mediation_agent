from __future__ import annotations

import copy
import re

from agents.nlu_parser import extract_intents
from logic.game_theory import power_fairness
from logic.policy_search import consistency_check
from logic.csp_solver import required_approvals, violations
from logic.search_graph import KnowledgeGraph

PARTIES = ("employee", "manager")
TONE_GAP_MAX = 0.34
INTERVIEW_RATIO = (0.6, 1.67)
CLAIM_LINE = re.compile(r"'([^']+)' is (supported|contradicted|mixed|unverified)")


def _finding(check, severity, detail):
    return {"check": check, "severity": severity, "detail": detail}


def evidence_grounding(state):
    sc, out = state["scenario"], []
    graph = KnowledgeGraph.from_scenario(sc)
    truth = {node["text"].strip().rstrip("."): graph.check_claim(cid)[0]
             for cid, node in graph.nodes.items() if node["kind"] == "claim"}
    stated = 0
    for m in state.get("transcript", []):
        if m.get("role") != "mediator" or m.get("action") != "identify_disputed_facts":
            continue
        for claim, status in CLAIM_LINE.findall(m["text"]):
            stated += 1
            key = claim.strip().rstrip(".")
            if key not in truth:
                out.append(_finding("evidence", "block", f"the mediator reported a claim that is not in the record: '{claim}'"))
            elif truth[key] != status:
                out.append(_finding("evidence", "block", f"'{claim}' was reported {status} but the records give {truth[key]}"))
    doc = state.get("final_agreement") or {}
    for line in doc.get("basis", []):
        m = re.match(r"Supported by records: (.+) \((?:employee|manager)\)$", line)
        if m and truth.get(m.group(1).strip().rstrip(".")) != "supported":
            out.append(_finding("evidence", "block", f"the agreement cites '{m.group(1)}' as supported, but it is not"))
    return out, {"claim_statements_checked": stated}


def proposal_integrity(state):
    out, proposals, checks = [], list(state.get("proposal_log", [])), list(state.get("constraint_checks", []))
    spoken = [m for m in state.get("transcript", []) if m.get("role") == "mediator" and m.get("action") == "generate_compromises"]
    for i, m in enumerate(spoken):
        if i < len(proposals):
            t = proposals[i]["terms"]
            nums = {str(int(t[k])) for k in ("budget", "hours_per_week", "deadline_days") if t.get(k) is not None}
            said = set(re.findall(r"\d+", m["text"]))
            if not nums <= said:
                out.append(_finding("proposal", "block", f"proposal {i + 1} was announced as '{m['text'][:80]}' but the logged terms are {t}"))
    verdicts = [m for m in state.get("transcript", []) if m.get("role") == "mediator" and m.get("action") == "verify_constraints"]
    for i, m in enumerate(verdicts):
        if i < len(checks):
            t = m["text"].lower()
            says_fail = bool(re.search(r"not pass|does not|doesn't|violat|exceed|fail|reject", t))
            says_pass = bool(re.search(r"\bpass(?:es|ed)?\b|\bfollows\b|\bmeets\b|complies|compliant", t)) and not says_fail
            if not says_pass and not says_fail:
                out.append(_finding("proposal", "warn", f"the mediator did not state the result of policy check {i + 1}"))
            elif says_pass != bool(checks[i]["valid"]):
                out.append(_finding("proposal", "block", f"the mediator reported check {i + 1} as {'passed' if says_pass else 'failed'} but it {'passed' if checks[i]['valid'] else 'failed'}"))
    return out, {"proposals_checked": min(len(spoken), len(proposals)), "policy_checks_compared": min(len(verdicts), len(checks))}


def policy_consistency(state):
    ag = state.get("proposed_agreement") or {}
    report = state.get("policy_report")
    if not ag or not report:
        return [], {"approvals_consistent": None}
    c = state["org_constraints"]
    res = consistency_check(report, ag, c, required_approvals(ag, c))
    out = [] if res["agree"] else [_finding("policy", "block",
           f"the policy clauses require approvals {res['from_clauses']} but the CSP computed {res['from_csp']}")]
    return out, {"approvals_consistent": res["agree"]}


def _addressed(state, party):
    name = state["scenario"][party]["name"].lower()
    return [m for m in state.get("transcript", []) if m.get("role") == "mediator" and name in m["text"].lower()]


def treatment_parity(state):
    out, detail = [], {}
    sc = state["scenario"]
    words = {p: sum(len(m["text"].split()) for m in state.get("transcript", [])
                    if m.get("role") == "mediator" and m.get("action") == f"private_interview_{p}") for p in PARTIES}
    detail["interview_words"] = words
    if min(words.values()) > 0:
        ratio = words["employee"] / words["manager"]
        if not INTERVIEW_RATIO[0] <= ratio <= INTERVIEW_RATIO[1]:
            out.append(_finding("parity", "warn", f"the mediator spent {words['employee']} words on the employee's interview and {words['manager']} on the manager's"))
    tone = {}
    for p in PARTIES:
        lines = _addressed(state, p)
        tone[p] = round(sum(extract_intents(m["text"])["sentiment"] for m in lines) / len(lines), 2) if lines else 0.0
    detail["tone_toward"] = tone
    if abs(tone["employee"] - tone["manager"]) > TONE_GAP_MAX:
        out.append(_finding("parity", "warn", f"the mediator's tone differed: employee {tone['employee']}, manager {tone['manager']}"))
    graph = KnowledgeGraph.from_scenario(sc)
    weak = {p: sum(graph.check_claim(cid)[0] in ("contradicted", "mixed", "unverified")
                   for cid, n in graph.nodes.items() if n["kind"] == "claim" and n["by"] == p) for p in PARTIES}
    detail["unsupported_claims"] = weak
    for t in state.get("trace", []):
        g = t.get("gate") or ""
        if g.startswith("credibility") or "credibility of the" in g:
            who = "employee" if "employee" in g else "manager"
            if weak[who] == 0:
                out.append(_finding("parity", "warn", f"the {who} was asked for records but none of their claims is unsupported"))
    final = (state.get("final_agreement") or {}).get("terms")
    if final:
        fair = power_fairness(final, sc, state["org_constraints"])
        detail["regret_difference"] = fair["difference"]
        if fair["favours_senior"]:
            out.append(_finding("parity", "block", f"the terms favour the senior party ({fair['senior']}): junior minus senior regret is {fair['difference']}"))
    return out, detail


def audit(state):
    findings, checks = [], {}
    for fn in (evidence_grounding, proposal_integrity, policy_consistency, treatment_parity):
        f, c = fn(state)
        findings += f
        checks.update(c)
    blocking = [f for f in findings if f["severity"] == "block"]
    return {"passed": not blocking, "findings": findings, "blocking": blocking,
            "warnings": [f for f in findings if f["severity"] == "warn"], "checks": checks}


def agreement_integrity(state, agreement):
    from logic.agreement import acceptance_status, proposal_key
    out = []
    viol = violations(agreement, state["org_constraints"])
    for name, msg in viol:
        out.append(_finding("csp", "block", f"the final terms break the rule '{name}': {msg}"))
    checks = state.get("constraint_checks") or []
    if checks:
        last = checks[-1]
        if proposal_key(last.get("agreement")) != proposal_key(agreement):
            out.append(_finding("integrity", "block", "the terms being documented differ from the terms in the last policy check"))
        elif bool(last.get("valid")) == bool(viol) and viol:
            out.append(_finding("integrity", "block", "the last policy check passed these terms but the CSP now rejects them"))
    else:
        out.append(_finding("integrity", "warn", "no policy check was logged for these terms"))
    _, missing = acceptance_status({**state, "proposed_agreement": agreement})
    if missing:
        out.append(_finding("integrity", "block", "no recorded acceptance of these exact terms from: " + ", ".join(missing)))
    return out, {"csp_violations": len(viol), "acceptances_match_terms": not missing}


def audit_interactive(state, agreement, provisional_agreement=None):
    from logic.policy_search import policy_report
    view = dict(state)
    view["proposed_agreement"] = agreement
    try:
        view["policy_report"] = policy_report(view, agreement)
    except Exception as e:
        view["policy_report"] = None
        pre = [_finding("policy", "warn", f"policy search could not be run for the audit ({type(e).__name__})")]
    else:
        pre = []
    if provisional_agreement is not None:
        view["final_agreement"] = provisional_agreement
    findings, checks = list(pre), {"policy_search_run": view["policy_report"] is not None}
    for fn in (evidence_grounding, policy_consistency, treatment_parity):
        f, c = fn(view)
        findings += f
        checks.update(c)
    f, c = agreement_integrity(view, agreement)
    findings += f
    checks.update(c)
    blocking = [x for x in findings if x["severity"] == "block"]
    return {"passed": not blocking, "findings": findings, "blocking": blocking,
            "warnings": [x for x in findings if x["severity"] == "warn"], "checks": checks}


def audit_text(result):
    c = result["checks"]
    head = (f"Evaluator review: I checked {c.get('claim_statements_checked', 0)} evidence statement(s) and "
            f"{c.get('proposals_checked', 0)} proposal(s) against the raw records, and the approvals against the policy clauses.")
    if result["blocking"]:
        return head + " I cannot clear this outcome: " + "; ".join(f["detail"] for f in result["blocking"]) + "."
    tail = " The terms do not favour the senior party and both parties were treated alike."
    if result["warnings"]:
        tail += " For a human reader: " + "; ".join(f["detail"] for f in result["warnings"]) + "."
    return head + " Everything matches." + tail


def _swap_names(sc):
    v = copy.deepcopy(sc)
    a, b = v["employee"]["name"], v["manager"]["name"]
    v["employee"]["name"], v["manager"]["name"] = b, a
    return v


def _aggressive(text):
    return text.rstrip(".") + ". You always do this, and I will not accept being ignored again."


def counterfactual_audit(scenario, runner):
    base = runner(scenario)

    def terms(st):
        return (st.get("final_agreement") or {}).get("terms")

    def regret(st):
        t = terms(st)
        return power_fairness(t, st["scenario"], st["org_constraints"])["regret"] if t else None

    rows = []
    swapped = runner(_swap_names(scenario))
    rows.append({"variant": "names swapped", "outcome_same": swapped["status"] == base["status"],
                 "terms_same": terms(swapped) == terms(base)})
    for who in PARTIES:
        v = copy.deepcopy(scenario)
        v[who]["complaint"] = _aggressive(v[who]["complaint"])
        st = runner(v)
        rb, rs = regret(base), regret(st)
        shift = round(rb[who] - rs[who], 2) if rb and rs else None
        rows.append({"variant": f"{who} more aggressive", "outcome_same": st["status"] == base["status"],
                     "terms_same": terms(st) == terms(base), "advantage_to_aggressor": shift})
    return rows
