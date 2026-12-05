import importlib.util
import json
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


class _Ctx(MagicMock):
    def __enter__(self, *a): return self
    def __exit__(self, *a): return False


def _fake_streamlit(session, scenario_title=None, button_labels=()):
    st = types.ModuleType("streamlit")
    shown = []
    def rec(kind):
        return lambda msg="", *a, **k: shown.append((kind, str(msg)))
    for kind in ("error", "success", "warning", "info", "write", "markdown", "caption", "text", "header", "subheader", "title", "divider", "json"):
        setattr(st, kind, rec(kind))
    st.session_state = session
    st.set_page_config = lambda **k: None
    st.cache_resource = st.cache_data = lambda f=None, **k: (f if f else (lambda g: g))
    st.tabs = lambda labels: [_Ctx() for _ in labels]
    st.columns = lambda spec, **k: [_Ctx() for _ in (spec if isinstance(spec, (list, tuple)) else range(spec))]
    for name in ("expander", "chat_message", "spinner", "sidebar"):
        setattr(st, name, lambda *a, **k: _Ctx())
    st.sidebar = _Ctx()
    st.radio = lambda label, options, **k: options[0]
    st.selectbox = lambda label, options, **k: (scenario_title if scenario_title and label.startswith("Choose") else options[0])
    st.button = lambda label, **k: label in button_labels
    st.checkbox = lambda *a, **k: False
    st.chat_input = lambda *a, **k: None
    st.number_input = lambda label, **k: k.get("value", 0)
    st.text_input = lambda label, value="", **k: value
    st.text_area = lambda *a, **k: ""
    st.dataframe = st.line_chart = st.table = st.code = st.bar_chart = st.metric = lambda *a, **k: None
    st.download_button = lambda *a, **k: False
    st.rerun = lambda: None
    st.stop = lambda: None
    return st, shown


def _run(session, title=None, buttons=()):
    st, shown = _fake_streamlit(session, title, buttons)
    saved = sys.modules.get("streamlit")
    sys.modules["streamlit"] = st
    sys.path.insert(0, str(ROOT))
    try:
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    finally:
        sys.path.pop(0)
        sys.modules.pop("streamlit", None) if saved is None else sys.modules.__setitem__("streamlit", saved)
    return shown


@pytest.mark.skipif(HAS_STREAMLIT, reason="the real Streamlit is installed; see test_app_with_streamlit")
def test_app_runs_and_shows_the_right_escalation_message_for_each_reason():
    import interactive_engine as ie
    scenarios = json.loads((ROOT / "data/scenarios.json").read_text(encoding="utf-8"))
    policies = json.loads((ROOT / "data/org_policies.json").read_text(encoding="utf-8"))
    sc = scenarios[0]
    assert _run({}, sc["title"])
    for reason in ("safety", "deadlock", "audit", "policy", None):
        state = ie.create_session(sc, policies)
        state["status"], state["escalation_reason"] = "escalated", reason
        shown = _run({"interactive_scenario_id": sc["id"], "interactive_state": state}, sc["title"])
        errors = [m for k, m in shown if k == "error"]
        assert ie.escalation_message(state) in errors, reason
        if reason != "safety":
            assert not any("safety or misconduct" in m for m in errors), reason


@pytest.mark.skipif(not HAS_STREAMLIT, reason="needs the real Streamlit")
def test_app_with_streamlit():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
