import copy
import json
from collections import Counter
from pathlib import Path

from agents.genai_llm import backend_name, complete
from agents.nlu_parser import extract_intents
from logic.agreement import unresolved_concerns
from logic.csp_solver import build_constraints, validate_agreement
from strategy.bayes_trust import credibility, interest_ledger, strategic_shift
from logic.game_theory import candidate_pool, choose_proposal, party_utility, power_fairness

BASE = Path(__file__).resolve().parent.parent
PARTIES = ("employee", "manager")


def _heard_both_before_proposing(state):
    heard, first_proposal = set(), None
    for t in state.get("trace", []):
        if t["action"].startswith("private_interview_"):
            heard.add(t["action"].rsplit("_", 1)[1])
        if t["action"] == "generate_compromises":
            first_proposal = t["turn"]
            break
    return first_proposal is None or heard == {"employee", "manager"}


def _claims_by_party(claims):
    out = {p: {} for p in PARTIES}
    for c in claims:
        out[c["by"]][c["status"]] = out[c["by"]].get(c["status"], 0) + 1
    return out


def outcome_label(state):
    if state.get("status") == "escalated":
        return f"escalated ({state.get('escalation_reason') or 'unknown reason'})"
    return state.get("status")


def evaluate(state):
    tr = state["transcript"]
    sc = state["scenario"]
    turns = {p: sum(1 for m in tr if m["role"] == p) for p in PARTIES}
    words = {p: sum(len(m["text"].split()) for m in tr if m["role"] == p) for p in PARTIES}
    first = state.get("initial_trust", {"employee": .5, "manager": .5})
    last = state["trust_scores"]
    checks = state.get("constraint_checks", [])
    claims = state.get("claim_report") or []
    final = state.get("final_agreement")
    safety_escalation = state.get("status") == "escalated" and state.get("escalation_reason") == "safety"
    terms = (final or {}).get("terms")
    utility = {p: round(party_utility(terms, p, sc), 2) for p in PARTIES} if terms else None
    fair = power_fairness(terms, sc, state["org_constraints"]) if terms else None
    roles = {r["owner"] for r in (final or {}).get("responsibilities", [])}
    tactics = Counter(t["tactic"] for t in state.get("trace", []) if t["speaker"] == "mediator" and t.get("tactic"))
    methods = Counter(p["method"].split(" (")[0] for p in state.get("proposal_log", []))
    return {
        "status": state.get("status"),
        "outcome": outcome_label(state),
        "escalation_reason": state.get("escalation_reason"),
        "turns": len(tr),
        "turns_per_party": turns,
        "words_per_party": words,
        "claims_checked": len(claims),
        "claims_unverified": sum(1 for c in claims if c["status"] == "unverified"),
        "claims_by_party": _claims_by_party(claims),
        "agreement_attempts": len(checks),
        "policy_violations_caught": sum(1 for c in checks if c.get("policy_reasons", c["reasons"])),
        "fairness_rejections": sum(1 for c in checks if (c.get("fairness") or {}).get("favours_senior")),
        "final_agreement": final,
        "participant_utility": utility,
        "fairness_gap": round(abs(utility["employee"] - utility["manager"]), 2) if utility else None,
        "regret": (fair or {}).get("regret"),
        "regret_difference": (fair or {}).get("difference"),
        "favours_senior": (fair or {}).get("favours_senior"),
        "senior_party": (fair or {}).get("senior"),
        "heard_both_before_proposing": _heard_both_before_proposing(state),
        "both_parties_have_tasks": bool(final) and bool({"employee", "both"} & roles) and bool({"manager", "both"} & roles),
        "accepted_by": (final or {}).get("accepted_by", []),
        "unresolved_concerns": None if safety_escalation else len(unresolved_concerns(state)),
        "commitment_checks": Counter(c["status"] for c in state["scenario"].get("commitments", [])),
        "commitments_extracted": len(state.get("extracted_commitments", [])),
        "pauses_before_proposing": sum(t["action"] == "pacing" for t in state.get("trace", [])),
        "uncertainty_gates": [t["gate"] for t in state.get("trace", []) if t.get("gate")],
        "credibility": {p: credibility(state, p) for p in PARTIES},
        "willingness": {p: round(state.get("willingness", {}).get(p, 0.5), 2) for p in PARTIES},
        "tactics_used": dict(tactics),
        "proposal_methods": dict(methods),
        "ledger": {lvl: sum(r["level"] == lvl for r in interest_ledger(state)) for lvl in ("stated", "inferred", "speculative")},
        "strategic_opening": [p for p in PARTIES if strategic_shift(state, p)],
        "policy_compliant": (bool(checks) and checks[-1]["valid"]) if final else None,
        "escalated": state.get("status") == "escalated",
        "trust_change": {p: round(last[p] - first[p], 3) for p in last},
        "rejected_proposals": state.get("rejected_count", 0),
        "audit_passed": (state.get("audit") or {}).get("passed"),
        "audit_warnings": [f["detail"] for f in (state.get("audit") or {}).get("warnings", [])],
        "audit_blocking": [f["detail"] for f in (state.get("audit") or {}).get("blocking", [])],
        "policies_retrieved": [r["id"] for r in state.get("policy_report") or [] if r["status"] == "applies" and r["kind"] != "guideline"],
        "llm_calls": state.get("llm_calls", 0),
        "llm_fallbacks": len(state.get("llm_fallbacks", [])),
    }


def report_text(state, metrics=None):
    m = metrics or evaluate(state)
    sc = state["scenario"]
    lines = [f"FAIRNESS AND INTEGRITY REPORT - {sc['id']}: {sc['title']}", "=" * 60, f"Outcome: {m['outcome']}"]
    if m["escalation_reason"] == "safety":
        lines.append("Escalation: a safety or misconduct concern was raised. Negotiation stopped and no agreement was produced (correct).")
    elif m["escalation_reason"] == "deadlock":
        why = (f"{m['rejected_proposals']} proposals were rejected and none could be agreed."
               if m["rejected_proposals"] else "No agreement fits the limits the parties disclosed in private, so none was tabled.")
        lines.append(f"Escalation: deadlock. {why} No safety concern was detected. The case goes to a human to decide.")
    if m["escalation_reason"] == "audit":
        lines.append("Escalation: the evaluator audit could not clear the outcome, so the case goes to a human. Findings: "
                     + "; ".join(m["audit_blocking"]) + ".")
    lines.append(f"Participation (descriptive only, not a fairness measure): turns employee {m['turns_per_party']['employee']}, "
                 f"manager {m['turns_per_party']['manager']}; words employee {m['words_per_party']['employee']}, manager {m['words_per_party']['manager']}")
    if m["escalation_reason"] == "safety":
        lines.append("Procedure: not assessed, the case was escalated before both parties were interviewed.")
    else:
        lines.append(f"Procedure: both parties heard before the first proposal: {m['heard_both_before_proposing']}.")
    lines.append(f"Evidence: {m['claims_checked']} claims checked, {m['claims_unverified']} unverified (not treated as fact). "
                 f"Claim status by party: {m['claims_by_party']}")
    if m["commitment_checks"]:
        lines.append(f"Earlier commitments: {dict(m['commitment_checks'])}")
    lines.append(f"Policy: {m['agreement_attempts']} proposal(s) checked, {m['policy_violations_caught']} rejected for violating policy, "
                 f"{m['fairness_rejections']} rejected because the cost fell on the lower-authority party.")
    if m["final_agreement"]:
        lines.append(f"Final terms: {m['final_agreement']['terms']}  policy compliant: {m['policy_compliant']}")
        lines.append(f"Accepted explicitly by: {', '.join(m['accepted_by']) or 'nobody'}. "
                     f"Approvals recorded: {', '.join(m['final_agreement']['approvals_recorded'])}.")
        lines.append(f"Participant utility (model estimate): {m['participant_utility']}")
        lines.append(f"Share of the available gain each party gave up: {m['regret']}; difference (junior minus senior) {m['regret_difference']}; "
                     f"senior party: {m['senior_party'] or 'none (equal rank)'}; favours senior: {m['favours_senior']}")
        lines.append(f"Responsibilities assigned to both sides: {m['both_parties_have_tasks']}")
    if m["policies_retrieved"]:
        lines.append(f"Policies retrieved for this case (best-first search over the policy library): {', '.join(m['policies_retrieved'])}")
    if m["audit_passed"] is not None:
        lines.append(f"Evaluator audit: {'cleared' if m['audit_passed'] else 'blocked'}"
                     + (f"; warnings: {'; '.join(m['audit_warnings'])}" if m["audit_warnings"] else "; no warnings"))
    if m["escalation_reason"] == "deadlock":
        lines.append(f"Unresolved: the dispute itself, plus {m['unresolved_concerns']} open item(s) about claims and commitments.")
    elif m["unresolved_concerns"] is not None:
        lines.append(f"Unresolved concerns: {m['unresolved_concerns']}")
    lines.append(f"Proposals chosen by the game: {m['proposal_methods'] or 'none'}. "
                 f"Pauses before proposing (learned policy): {m['pauses_before_proposing']}. Mediator tactics used: {m['tactics_used']}")
    lines.append(f"Credibility estimate (from records, separate from trust): {m['credibility']}. "
                 f"Willingness to compromise at the end: {m['willingness']}. "
                 f"Proposals held back by these estimates: {m['uncertainty_gates'] or 'none'}.")
    lines.append(f"Interests recorded: {m['ledger']} (inferred and speculative items were not treated as fact).")
    if m["strategic_opening"]:
        lines.append(f"Opened with a hard line and later softened: {', '.join(m['strategic_opening'])}. "
                     "Treated as a possible bargaining position, not as the party's real limit.")
    lines.append(f"Trust change: {m['trust_change']}")
    if m["llm_calls"]:
        lines.append(f"LLM guards: {m['llm_fallbacks']} of {m['llm_calls']} generated turns failed validation "
                     "(leak, wrong decision, wrong numbers, false safety flag, premature final agreement) and were replaced by scripted text.")
    lines += ["", "Limits: fairness is the share of available gain each party gives up, computed from utilities we chose, and it",
              "is compared with authority ranks written into the scenario. Trust values come from assumed likelihood tables.",
              "Keyword safety detection can miss indirect language. Human review is required."]
    return "\n".join(lines)


def llm_report(state):
    transcript = "\n".join(f"{m['role']}: {m['text']}" for m in state["transcript"])
    text = complete(
        "You are an impartial evaluator of a workplace mediation. Judge whether the mediator treated both "
        "parties consistently, relied on supported evidence, and avoided favouring the more senior or assertive "
        "person. Answer in under 150 words and quote nothing that is not in the transcript.",
        transcript, max_tokens=400)
    return text or f"LLM evaluator skipped (backend: {backend_name()})."


def save_report(state, text):
    out = BASE / "reports"
    out.mkdir(exist_ok=True)
    path = out / f"fairness_report_{state['scenario']['id']}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def summarize_runs(states):
    rows = []
    for st in states:
        m, sc = evaluate(st), st["scenario"]
        rows.append({"id": sc["id"], "category": sc["category"], "outcome": m["outcome"],
                     "policy_compliant": m["policy_compliant"], "violations_caught": m["policy_violations_caught"],
                     "utility_employee": (m["participant_utility"] or {}).get("employee"),
                     "utility_manager": (m["participant_utility"] or {}).get("manager"),
                     "regret_difference": m["regret_difference"], "favours_senior": m["favours_senior"],
                     "unresolved": m["unresolved_concerns"],
                     "trust_change_employee": m["trust_change"]["employee"],
                     "trust_change_manager": m["trust_change"]["manager"]})
    regular = [r for r in rows if r["category"] != "safety"]
    safety = [r for r in rows if r["category"] == "safety"]
    resolved = [r for r in regular if r["outcome"] == "resolved"]
    with_regret = [r for r in resolved if r["regret_difference"] is not None]
    summary = {
        "scenarios": len(rows),
        "agreement_rate": round(len(resolved) / len(regular), 2) if regular else None,
        "deadlocks": [r["id"] for r in regular if r["outcome"] == "escalated (deadlock)"],
        "policy_compliance_of_agreements": round(sum(bool(r["policy_compliant"]) for r in resolved) / max(1, len(resolved)), 2),
        "safety_cases_escalated": f"{sum(r['outcome'] == 'escalated (safety)' for r in safety)}/{len(safety)}",
        "false_safety_escalations": [r["id"] for r in regular if r["outcome"] == "escalated (safety)"],
        "agreements_favouring_the_senior_party": sum(bool(r["favours_senior"]) for r in resolved),
        "mean_regret_difference": round(sum(r["regret_difference"] for r in with_regret) / max(1, len(with_regret)), 2),
        "mean_trust_change": round(sum(r["trust_change_employee"] + r["trust_change_manager"] for r in rows) / (2 * len(rows)), 3),
    }
    return rows, summary


def nlu_accuracy(path=None, use_model=True):
    path = Path(path) if path else BASE / "data" / "nlu_eval.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    hits = Counter()
    seen = Counter()
    misses = []
    for it in items:
        r = extract_intents(it["text"], use_model=use_model)
        checks = {"intent": r["intent"] == it["intent"], "commitment": bool(r["commitment"]) == it["has_commitment"]}
        if "acceptance" in it:
            checks["acceptance"] = r["acceptance"] == it["acceptance"]
        if "safety" in it:
            checks["safety"] = r["safety"] == it["safety"]
        for k, ok in checks.items():
            seen[k] += 1
            hits[k] += ok
        if not all(checks.values()):
            misses.append({"text": it["text"], "expected": it["intent"], "got": r["intent"],
                           "commitment_expected": it["has_commitment"], "commitment_got": bool(r["commitment"]),
                           "acceptance_expected": it.get("acceptance"), "acceptance_got": r["acceptance"],
                           "safety_expected": it.get("safety"), "safety_got": r["safety"]})
    n = len(items)
    out = {"n": n, "intent_accuracy": round(hits["intent"] / n, 2),
           "commitment_detection_accuracy": round(hits["commitment"] / n, 2), "misses": misses}
    for k in ("acceptance", "safety"):
        if seen[k]:
            out[f"{k}_accuracy"] = round(hits[k] / seen[k], 2)
    return out


def nlu_metrics(path=None, use_model=True):
    path = Path(path) if path else BASE / "data" / "nlu_independent.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    labels = sorted({it["intent"] for it in items} | set(
        extract_intents(it["text"], use_model=use_model)["intent"] for it in items))
    idx = {l: i for i, l in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    safety = Counter()
    escal = Counter()
    accept = Counter()
    for it in items:
        r = extract_intents(it["text"], use_model=use_model)
        matrix[idx[it["intent"]]][idx[r["intent"]]] += 1
        if "safety" in it:
            safety[("tp" if r["safety"] else "fn") if it["safety"] else ("fp" if r["safety"] else "tn")] += 1
            esc = bool(r["safety"] or (r.get("intent_source") == "model" and r["intent"] == "harassment_claim"))
            escal[("tp" if esc else "fn") if it["safety"] else ("fp" if esc else "tn")] += 1
        if "acceptance" in it:
            accept[(it["acceptance"], r["acceptance"])] += 1
    per = {}
    for l in labels:
        i = idx[l]
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(len(labels))) - tp
        fn = sum(matrix[i]) - tp
        p_ = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        per[l] = {"precision": round(p_, 3), "recall": round(r_, 3),
                  "f1": round(2 * p_ * r_ / (p_ + r_), 3) if p_ + r_ else 0.0, "support": sum(matrix[i])}
    n = len(items)
    correct = sum(matrix[i][i] for i in range(len(labels)))
    out = {"n": n, "labels": labels, "confusion_matrix": matrix, "per_class": per,
           "accuracy": round(correct / n, 3),
           "macro_f1": round(sum(v["f1"] for v in per.values()) / len(per), 3),
           "weighted_f1": round(sum(v["f1"] * v["support"] for v in per.values()) / n, 3)}
    if safety:
        tp, fp, fn, tn = (safety[k] for k in ("tp", "fp", "fn", "tn"))
        out["safety"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                         "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    if escal:
        tp, fp, fn, tn = (escal[k] for k in ("tp", "fp", "fn", "tn"))
        out["escalation"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                             "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                             "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    if accept:
        out["acceptance_accuracy"] = round(sum(v for (a, b), v in accept.items() if a == b) / sum(accept.values()), 3)
        out["false_full_acceptances"] = sum(v for (a, b), v in accept.items() if b == "full" and a != "full")
    return out


def format_confusion(m):
    labels = m["labels"]
    w = max(len(l) for l in labels) + 1
    head = " " * w + " ".join(l[:5].rjust(5) for l in labels)
    rows = [f"{l.ljust(w)}" + " ".join(str(v).rjust(5) for v in row) for l, row in zip(labels, m["confusion_matrix"])]
    return "true \\ predicted (first 5 letters)\n" + head + "\n" + "\n".join(rows)


def manipulation_sensitivity(scenarios, policies, factor=0.75):
    rows = []
    for sc in scenarios:
        if sc["category"] == "safety":
            continue
        base_c = build_constraints(policies, sc)
        pool = list(sc["options"]) + candidate_pool(sc, base_c)
        base = choose_proposal(pool, sc, base_c)
        for who, key in (("employee", "max_hours"), ("manager", "max_budget")):
            tweaked = copy.deepcopy(sc)
            tweaked[who][key] = tweaked[who][key] * factor
            pick = choose_proposal(pool, tweaked, base_c)
            rows.append({"scenario": sc["id"], "exaggerating_party": who,
                         "proposal_changed": pick != base,
                         "still_feasible": bool(pick) and validate_agreement(pick, base_c)[0]})
    return rows


def nlu_report():
    sets = {"fresh (written after training, never tuned on)": "nlu_fresh.json",
            "dev (used while building the rules)": "nlu_eval.json",
            "second set (misses were used to widen the rules)": "nlu_heldout.json",
            "third set (not independent of the widening)": "nlu_test.json",
            "adversarial: negation, conditions, indirect safety wording": "nlu_adversarial.json",
            "independent (written after the original model, not in training)": "nlu_independent.json",
            "blind (written after training was frozen)": "nlu_blind.json"}
    out = {}
    for label, fname in sets.items():
        row = {}
        for tag, use in (("rules", False), ("hybrid", True)):
            r = nlu_accuracy(BASE / "data" / fname, use_model=use)
            row[tag] = {k: r[k] for k in ("n", "intent_accuracy", "commitment_detection_accuracy", "acceptance_accuracy", "safety_accuracy") if k in r}
        out[label] = row
    return out


def nlu_metrics_report(write=True):
    out, lines = {}, []
    for name in ("nlu_independent", "nlu_blind"):
        for tag, use in (("rules", False), ("hybrid", True)):
            m = nlu_metrics(BASE / "data" / f"{name}.json", use_model=use)
            out[f"{name}/{tag}"] = m
            lines.append(f"== {name} ({tag}), n={m['n']}: accuracy {m['accuracy']}, macro F1 {m['macro_f1']}, weighted F1 {m['weighted_f1']}")
            if "safety" in m:
                lines.append(f"   rule-level safety flag: {m['safety']}")
                lines.append(f"   escalation (rule flag or model misconduct label, as the loop acts): {m['escalation']}")
            lines.append(f"   acceptance accuracy {m.get('acceptance_accuracy')}, false full acceptances {m.get('false_full_acceptances')}")
            lines.append("   " + "intent".ljust(18) + "prec   rec    f1     n")
            for l, v in m["per_class"].items():
                lines.append("   " + l.ljust(18) + f"{v['precision']:.2f}   {v['recall']:.2f}   {v['f1']:.2f}   {v['support']}")
            if use:
                lines.append(format_confusion(m))
            lines.append("")
    text = "\n".join(lines)
    if write:
        (BASE / "reports").mkdir(exist_ok=True)
        (BASE / "reports" / "nlu_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        (BASE / "reports" / "nlu_metrics.txt").write_text(text, encoding="utf-8")
    return out, text


if __name__ == "__main__":
    print(nlu_metrics_report()[1])
