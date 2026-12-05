from __future__ import annotations

import json
from pathlib import Path

from strategy.rl_policy import state_key

PACING_ACTIONS = ["propose", "summarize", "ask_clarification", "deescalate", "separate"]
Q_PATH = Path(__file__).resolve().parents[1] / "data" / "pacing_q.json"


def pacing_key(state):
    trust, _group, hostile, open_issue = state_key(state)
    return f"{trust}|{hostile}|{open_issue}|{min(state.get('rejected_count', 0), 2)}|{min(state.get('pacing_steps', 0), 2)}"


class PacingPolicy:
    def __init__(self, q, base):
        self.q, self.base = q, base

    def choose_action(self, state):
        if state.get("current_action") == "generate_compromises":
            row = self.q.get(pacing_key(state))
            if row:
                return max(PACING_ACTIONS, key=lambda a: (row.get(a, 0.0), a == "propose"))
            return "propose"
        return self.base.choose_action(state)


def load_policy(base, path=Q_PATH):
    return load_table_policy(base, path)


def load_best_policy(base):
    from strategy.pacing_linear import LinearPacing, load_weights
    w = load_weights()
    return LinearPacing(w, base) if w else load_policy(base)


def load_table_policy(base, path=Q_PATH):
    try:
        q = json.loads(Path(path).read_text(encoding="utf-8"))["q"]
    except (OSError, ValueError, KeyError):
        return base
    return PacingPolicy(q, base)
