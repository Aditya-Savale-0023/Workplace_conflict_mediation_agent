from agents.nlu_parser import extract_intents


def test_never_crashes():
    for bad in (None, "", "   ", 123):
        assert extract_intents(bad)["intent"] == "unknown"


def test_core_intents():
    assert extract_intents("You ignored my messages, it was too late.")["intent"] == "blame"
    assert extract_intents("I agree to 42 hours per week.")["intent"] == "accept"
    assert extract_intents("I cannot accept a budget of 5800.")["intent"] == "refuse"
    assert extract_intents("Please give me a clear plan.")["intent"] == "request"


def test_safety_and_numbers():
    r = extract_intents("My supervisor has been harassing me and I do not feel safe.")
    assert r["safety"] and r["intent"] == "harassment_claim"
    r = extract_intents("I agree to a budget of 4,200.")
    assert r["amount"] == 4200.0 and r["target"] == "budget"


def test_condition_extracted():
    assert extract_intents("I can compromise only if the deadline moves.")["condition"] == "the deadline moves"


def test_commitment_extracted_with_due_date():
    r = extract_intents("I will send the updated plan by Friday.")
    assert r["intent"] == "promise" and r["commitment"] == {"action": "send the updated plan", "due": "by friday"}
    assert extract_intents("The report was late.")["commitment"] is None


def test_disagreement_detected():
    assert extract_intents("That's not true, I never promised that.")["intent"] == "disagree"


def test_labelled_set_accuracy_stays_high():
    from strategy.evaluator import nlu_accuracy
    r = nlu_accuracy()
    assert r["intent_accuracy"] >= 0.9 and r["commitment_detection_accuracy"] >= 0.9


def test_threats_and_refusals_are_not_commitments():
    assert extract_intents("Give me the lead role or I will quit.")["commitment"] is None
    assert extract_intents("I will not do the extra shifts.")["commitment"] is None


def test_wider_safety_vocabulary():
    for text in ("I have been bullied by my supervisor for months.", "He keeps shouting at me in front of everyone."):
        assert extract_intents(text)["safety"]


def test_second_labelled_set_regression():
    from strategy.evaluator import nlu_accuracy
    assert nlu_accuracy("data/nlu_heldout.json")["intent_accuracy"] >= 0.85
