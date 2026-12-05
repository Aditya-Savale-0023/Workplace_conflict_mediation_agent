import json
import re
from pathlib import Path

from agents.nlu_parser import extract_intents
from strategy.evaluator import format_confusion, nlu_metrics

DATA = Path(__file__).resolve().parents[1] / "data"
EVAL_SETS = ["nlu_independent", "nlu_blind"]
OTHER_SETS = ["nlu_fresh", "nlu_eval", "nlu_heldout", "nlu_test", "nlu_adversarial"]


def _words(s):
    return set(re.findall(r"[a-z']+", s.lower()))


def test_no_evaluation_sentence_is_in_the_training_data():
    train = [_words(r["text"]) for r in json.loads((DATA / "nlu_train.json").read_text(encoding="utf-8"))]
    for name in EVAL_SETS + OTHER_SETS:
        for it in json.loads((DATA / f"{name}.json").read_text(encoding="utf-8")):
            w = _words(it["text"])
            worst = max(len(w & t) / len(w | t) for t in train)
            assert worst < 0.7, f"{name}: '{it['text']}' is a near-duplicate of a training sentence"


def test_the_two_new_sets_do_not_overlap_each_other():
    a = {r["text"].lower() for r in json.loads((DATA / "nlu_independent.json").read_text(encoding="utf-8"))}
    b = {r["text"].lower() for r in json.loads((DATA / "nlu_blind.json").read_text(encoding="utf-8"))}
    assert not a & b


def test_metrics_are_complete_and_consistent():
    m = nlu_metrics(DATA / "nlu_independent.json")
    n = len(m["labels"])
    assert len(m["confusion_matrix"]) == n and all(len(r) == n for r in m["confusion_matrix"])
    assert sum(map(sum, m["confusion_matrix"])) == m["n"]
    for v in m["per_class"].values():
        assert 0 <= v["precision"] <= 1 and 0 <= v["recall"] <= 1 and 0 <= v["f1"] <= 1
    assert round(sum(m["confusion_matrix"][i][i] for i in range(n)) / m["n"], 3) == m["accuracy"]
    assert "true" in format_confusion(m)


def test_model_helps_on_wording_the_rules_do_not_know():
    for name in EVAL_SETS:
        rules = nlu_metrics(DATA / f"{name}.json", use_model=False)
        hybrid = nlu_metrics(DATA / f"{name}.json", use_model=True)
        assert hybrid["accuracy"] > rules["accuracy"] + 0.2
        assert hybrid["macro_f1"] >= 0.6


def test_protected_decisions_do_not_come_from_the_model():
    for name in EVAL_SETS:
        m = nlu_metrics(DATA / f"{name}.json")
        assert m["false_full_acceptances"] == 0
        assert m["escalation"]["recall"] >= 0.8
    for t in ["That sounds alright, I suppose.", "Let's just go with it, then.", "Whatever you decide is okay."]:
        r = extract_intents(t)
        assert not r["explicit_accept"] or r["intent_source"] == "rules"


def test_conditions_partials_and_negation():
    r = extract_intents("I can agree to that, but it hinges on payroll confirming the dates.")
    assert r["acceptance"] == "conditional" and not r["explicit_accept"]
    r = extract_intents("I accept the timeline; the budget part I can't sign.")
    assert r["acceptance"] == "partial" and not r["explicit_accept"]
    assert not extract_intents("No one made me feel unsafe; the problem is purely the pay gap.")["safety"]
    assert extract_intents("She grabbed my arm and wouldn't let go.")["safety"]
