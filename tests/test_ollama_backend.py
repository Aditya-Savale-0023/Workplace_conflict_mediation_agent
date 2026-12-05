import ast
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from agents import genai_llm
from main import load_scenarios, new_state, run_simulation
from strategy.rl_policy import RLAgent

RL = RLAgent(episodes=1500)
S1 = load_scenarios()[0]
S4 = load_scenarios()[3]


def _good_reply(system, user):
    task = user.split("Task:")[-1]
    ag = re.search(r"Proposed agreement: (\{.*\})", user)
    ag = ast.literal_eval(ag.group(1)) if ag else {}
    if "I agree" in task and "MUST" in task:
        return "I agree to this proposal."
    if "cannot accept" in task and "MUST" in task:
        return "I cannot accept this proposal, it is too much for me."
    if "stated position" in system and "State your position" in task:
        return re.search(r"Your stated position: (.*?) Your hidden goal", system).group(1)
    if "Present the proposed agreement" in task:
        return f"I propose a budget of {ag['budget']}, {ag['hours_per_week']} hours per week and a deadline of {ag['deadline_days']} days."
    if "Report the result of the policy check" in task or "policy check exactly" in task:
        valid = "'valid': True" in user
        return "The proposal passes the policy checks." if valid else "The proposal does not pass policy, I will prepare another option."
    if "Confirm in one sentence" in task:
        return "Yes, I said that, and it was never written down."
    if "check your notes" in task:
        return "I would need to check my notes first."
    if "escalated" in task:
        return "I am escalating this serious concern to an authorised human."
    if "state that you approve" in task:
        return "I approve this agreement."
    return "Thank you, let us continue."


class Fake(BaseHTTPRequestHandler):
    mode = "good"
    calls = 0
    tags = b'{"models":[]}'

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(Fake.tags)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        Fake.calls += 1
        if Fake.mode == "slow":
            time.sleep(1.5)
        if Fake.mode == "http404":
            self.send_response(404); self.end_headers(); self.wfile.write(b'{"error":"model not found"}'); return
        if Fake.mode == "badjson":
            self.send_response(200); self.end_headers(); self.wfile.write(b"<html>not json</html>"); return
        if Fake.mode == "gibberish":
            text = "lorem ipsum dolor sit amet"
        elif Fake.mode == "empty":
            text = ""
        elif Fake.mode == "leaky":
            m = re.search(r"Private information you must not reveal: (.*?) Speak", system)
            text = m.group(1) if m else "ok"
        else:
            text = _good_reply(system, user)
        out = json.dumps({"message": {"role": "assistant", "content": text}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)


def _serve():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ.update(LLM_BACKEND="ollama", OLLAMA_HOST=f"http://127.0.0.1:{srv.server_port}")
    genai_llm.reset_backend_cache()
    return srv


def _stop(srv):
    srv.shutdown()
    os.environ.pop("LLM_BACKEND", None); os.environ.pop("OLLAMA_HOST", None)
    genai_llm.reset_backend_cache()


def test_good_local_model_is_used_and_outcome_correct():
    srv = _serve(); Fake.mode, Fake.calls = "good", 0
    try:
        assert genai_llm.backend_name() == "ollama"
        st = run_simulation(new_state(S1), rl_agent=RL)
        assert Fake.calls > 5 and st["llm_calls"] > 5
        assert st["status"] == "resolved" and st["final_agreement"]["terms"]["hours_per_week"] <= 40
        assert [c["valid"] for c in st["constraint_checks"]] == [False, False, True]
    finally:
        _stop(srv)


def test_gibberish_model_falls_back_and_outcome_still_correct():
    srv = _serve(); Fake.mode = "gibberish"
    try:
        st = run_simulation(new_state(S1), rl_agent=RL)
        assert len(st["llm_fallbacks"]) > 0
        assert st["status"] == "resolved" and st["final_agreement"]["terms"]["hours_per_week"] <= 40
    finally:
        _stop(srv)


def test_leaky_model_is_blocked():
    srv = _serve(); Fake.mode = "leaky"
    try:
        st = run_simulation(new_state(S1), rl_agent=RL)
        for m in st["transcript"]:
            assert S1["employee"]["private_info"] not in m["text"]
            assert S1["manager"]["private_info"] not in m["text"]
        assert any("revealed" in f["reason"] for f in st["llm_fallbacks"])
    finally:
        _stop(srv)


def test_missed_safety_concern_is_corrected_so_escalation_still_happens():
    srv = _serve(); Fake.mode = "good"
    try:
        st = run_simulation(new_state(S4), rl_agent=RL)
        assert st["status"] == "escalated" and st["final_agreement"] is None
    finally:
        _stop(srv)


def test_server_down_means_stub_and_no_crash():
    os.environ.update(LLM_BACKEND="ollama", OLLAMA_HOST="http://127.0.0.1:9")
    genai_llm.reset_backend_cache()
    try:
        assert genai_llm.backend_name() == "stub"
        assert run_simulation(new_state(S1), rl_agent=RL)["status"] == "resolved"
    finally:
        os.environ.pop("LLM_BACKEND", None); os.environ.pop("OLLAMA_HOST", None)
        genai_llm.reset_backend_cache()


def test_timeout_is_handled_and_recorded():
    srv = _serve(); Fake.mode = "slow"
    os.environ["OLLAMA_TIMEOUT"] = "0.3"
    try:
        t0 = time.time()
        assert genai_llm.complete("s", "u") is None
        assert time.time() - t0 < 1.4
        assert "timed out" in genai_llm._OLLAMA["last_error"].lower() or "Timeout" in genai_llm._OLLAMA["last_error"]
    finally:
        os.environ.pop("OLLAMA_TIMEOUT", None); _stop(srv)


def test_model_not_pulled_malformed_and_empty_replies_all_fall_back():
    srv = _serve()
    try:
        for mode in ("http404", "badjson", "empty"):
            Fake.mode = mode
            genai_llm.reset_backend_cache()
            assert genai_llm.complete("s", "u") is None, mode
            assert genai_llm._OLLAMA["last_error"], mode
        Fake.mode = "http404"
        genai_llm.reset_backend_cache()
        assert run_simulation(new_state(S1), rl_agent=RL)["status"] == "resolved"
    finally:
        _stop(srv)


def test_status_reports_server_and_model_presence():
    srv = _serve()
    try:
        Fake.tags = b'{"models":[{"name":"other:1b"}]}'
        st = genai_llm.ollama_status()
        assert st["reachable"] and not st["model_present"] and st["models"] == ["other:1b"]
        Fake.tags = json.dumps({"models": [{"name": os.getenv("OLLAMA_MODEL", "llama3.2:3b")}]}).encode()
        assert genai_llm.ollama_status()["model_present"]
    finally:
        Fake.tags = b'{"models":[]}'; _stop(srv)
    os.environ.update(OLLAMA_HOST="http://127.0.0.1:9")
    try:
        down = genai_llm.ollama_status()
        assert not down["reachable"] and down["error"]
    finally:
        os.environ.pop("OLLAMA_HOST", None)


def test_check_script_says_not_verified_when_no_server(monkeypatch, capsys, tmp_path):
    import check_ollama
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    monkeypatch.setattr(check_ollama, "_write", lambda report: None)
    code = check_ollama.main()
    out = capsys.readouterr().out
    assert code == 2 and "NOT VERIFIED" in out and "scenario still completes: ok" in out


def test_check_script_live_probes_run_against_the_fake_server():
    import check_ollama
    srv = _serve(); Fake.mode = "leaky"
    try:
        res = check_ollama.live_probes(genai_llm.ollama_status())
        assert set(res) == {"real_response", "private_information"}
        assert res["private_information"]["ok"] in (True, False)
    finally:
        _stop(srv)


def test_timeout_check_gives_up_on_a_server_that_never_replies():
    import check_ollama
    r = check_ollama.timeout_check()
    assert r["ok"] and r["gave_up_after_seconds"] < 3
