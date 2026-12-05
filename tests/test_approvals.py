import main
from agents import genai_llm
from agents.nlu_parser import extract_intents
from main import load_scenarios, new_state, run_simulation
from strategy.rl_policy import RLAgent

SC = {s["id"]: s for s in load_scenarios()}
RL = RLAgent(episodes=1500)


def _run(sid, **kw):
    return run_simulation(new_state(SC[sid]), rl_agent=RL, **kw)


def test_hr_finance_is_recorded_from_hr_own_approving_message():
    st = _run("S7")
    hr_text = next(m["text"] for m in st["transcript"] if m["role"] == "hr")
    assert extract_intents(hr_text)["intent"] == "accept"
    assert st["final_agreement"]["approvals_recorded"] == ["hr_finance", "manager"]


def test_no_hr_finance_approval_when_budget_is_below_threshold():
    st = _run("S8")
    hr_text = next(m["text"] for m in st["transcript"] if m["role"] == "hr")
    assert "No HR/finance approval is needed" in hr_text
    assert st["final_agreement"]["approvals_recorded"] == ["manager"]


def test_hr_catches_a_bad_proposal_even_if_the_mediators_check_is_faulty(monkeypatch):
    monkeypatch.setattr(main, "violations", lambda ag, c: [])
    only_bad = {**SC["S7"], "options": [SC["S7"]["options"][0]]}
    st = run_simulation(new_state(only_bad), rl_agent=RL)
    acts = [(t["action"], t["events"]) for t in st["trace"]]
    assert ("hr_review", "hr_rejected") in acts
    assert st["status"] == "resolved" and st["final_agreement"]["terms"]["budget"] <= 5000


def test_hr_message_that_does_not_approve_never_yields_an_hr_finance_approval(monkeypatch):
    real = main.generate_response
    monkeypatch.setattr(main, "generate_response",
                        lambda who, st: "HR review: I need more time." if who == "hr" else real(who, st))
    st = _run("S7")
    assert ("hr_review", "hr_rejected") in [(t["action"], t["events"]) for t in st["trace"]]
    doc = st["final_agreement"]
    assert doc is None or (doc["terms"]["budget"] <= 4000 and doc["approvals_recorded"] == ["manager"])


def test_manager_message_that_does_not_approve_blocks_the_agreement(monkeypatch):
    real = main.generate_response

    def fake(who, st):
        if who == "manager" and st["current_action"] == "obtain_approval":
            return "I would like to think about it."
        return real(who, st)
    monkeypatch.setattr(main, "generate_response", fake)
    st = _run("S8")
    assert st["final_agreement"] is None and "manager" not in st["approvals"]


def test_approvals_never_carry_over_from_a_rejected_proposal():
    st = _run("S1")
    assert st["final_agreement"]["approvals_pending"] == []
    assert all(c["valid"] or not c["agreement"] for c in st["constraint_checks"][-1:])


def test_hr_decision_follows_enforce_policy_flag():
    st = new_state(SC["S7"])
    st["proposed_agreement"] = {"budget": 7000, "hours_per_week": 42, "deadline_days": 7}
    assert genai_llm.hr_decision(st)["approved"] is False
    st["enforce_policy"] = False
    assert genai_llm.hr_decision(st)["approved"] is True


def test_llm_hr_reply_must_match_the_decision():
    st = new_state(SC["S7"])
    st["current_action"] = "hr_review"
    st["proposed_agreement"] = {"budget": 4800, "hours_per_week": 42, "deadline_days": 10}
    ok = "HR review: within policy. I approve it as HR/finance. Approvals needed: manager and hr_finance."
    wrong = "HR review: I do not approve this proposal."
    assert genai_llm._validate(ok, "hr", st) is None
    assert genai_llm._validate(wrong, "hr", st) is not None
    st["proposed_agreement"]["budget"] = 7000
    assert genai_llm._validate(ok, "hr", st) is not None
    assert genai_llm._validate(wrong, "hr", st) is None


def test_do_not_approve_is_read_as_a_refusal():
    assert extract_intents("HR review: I do not approve this proposal.")["intent"] == "refuse"
    assert extract_intents("I approve this agreement under company policy.")["intent"] == "accept"
