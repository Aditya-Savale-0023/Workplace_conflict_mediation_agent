from __future__ import annotations

import json
import re


def _backend_up():
    from agents.genai_llm import backend_name
    return backend_name() != "stub"


def choose(role, persona, view, options, default, state, key):
    cache = state.setdefault("decision_cache", {})
    if key in cache:
        return cache[key]
    result = (default, "code", None)
    if len(options) > 1 and _backend_up():
        from agents.genai_llm import complete
        listing = "\n".join(f"- {n}: {o['summary']} (scores: " + ", ".join(f"{k} {v:.2f}" for k, v in o["scores"].items()) + ")"
                            for n, o in options.items())
        system = (persona + " You decide for yourself. You only know what is in your view below. "
                  "Reply with JSON only: {\"choice\": <one option name>, \"reason\": <one short sentence in your own words>}.")
        user = f"Your view:\n{json.dumps(view, default=str)[:3500]}\n\nOptions:\n{listing}\n\nThe code's default is: {default}."
        text = complete(system, user, max_tokens=160, temperature=0.4)
        m = re.search(r"\{.*?\}", text or "", re.S)
        try:
            out = json.loads(m.group(0)) if m else {}
        except ValueError:
            out = {}
        if out.get("choice") in options:
            result = (out["choice"], "model", str(out.get("reason", ""))[:200])
        else:
            state.setdefault("llm_fallbacks", []).append({"turn": state.get("turn"), "speaker": role, "action": "decision",
                                                          "reason": "model did not name an offered option"})
    cache[key] = result
    state.setdefault("decision_log", []).append({"turn": state.get("turn"), "role": role, "choice": result[0],
                                                 "source": result[1], "default": default, "reason": result[2]})
    return result
