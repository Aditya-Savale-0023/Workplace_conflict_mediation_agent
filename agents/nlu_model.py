from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "data" / "nlu_model.json"
TRAIN_PATH = BASE / "data" / "nlu_train.json"

LABELS = ["blame", "threat", "refuse", "accept", "disagree", "concession", "offer", "request",
          "promise", "harassment_claim", "statement"]
_NEG = {"not", "no", "never", "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "wasn't",
        "aren't", "wouldn't", "couldn't", "shouldn't", "nobody", "without", "neither", "nor"}
_BREAK = set(".,;:!?") | {"but", "however", "although", "though", "except", "yet"}


def tokenize(text: str) -> list[str]:
    text = re.sub(r"\d[\d,]*(?:\.\d+)?", " <num> ", (text or "").lower().replace("’", "'"))
    return re.findall(r"<num>|[a-z']+|[.,;:!?]", text)


def features(text: str) -> dict[str, float]:
    toks = tokenize(text)
    marked, left = [], 0
    for t in toks:
        if t in _BREAK:
            left = 0
            continue
        if t in _NEG or t.endswith("n't"):
            left = 3
            marked.append(t)
            continue
        marked.append(("NOT_" + t) if left > 0 else t)
        left = max(0, left - 1)
    f: dict[str, float] = {"<bias>": 1.0}
    for i, w in enumerate(marked):
        f["w:" + w] = f.get("w:" + w, 0) + 1
        if i + 1 < len(marked):
            k = f"b:{w}_{marked[i + 1]}"
            f[k] = f.get(k, 0) + 1
        bare = w.replace("NOT_", "")
        if len(bare) >= 4:
            padded = f"^{bare}$"
            for j in range(len(padded) - 2):
                k = "c:" + ("NOT_" if w.startswith("NOT_") else "") + padded[j:j + 3]
                f[k] = f.get(k, 0) + 0.3
    norm = math.sqrt(sum(v * v for v in f.values())) or 1.0
    return {k: v / norm for k, v in f.items()}


def _softmax(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


class IntentModel:
    def __init__(self, weights: dict[str, dict[str, float]] | None = None):
        self.w = weights or {c: {} for c in LABELS}

    def predict_proba(self, text: str) -> dict[str, float]:
        f = features(text)
        z = [sum(self.w[c].get(k, 0.0) * v for k, v in f.items()) for c in LABELS]
        return dict(zip(LABELS, _softmax(z)))

    def predict(self, text: str) -> tuple[str, float]:
        p = self.predict_proba(text)
        label = max(p, key=p.get)
        return label, p[label]

    def fit(self, rows: list[tuple[str, str]], epochs: int = 40, lr: float = 0.8, l2: float = 1e-4, seed: int = 0):
        rng = random.Random(seed)
        data = [(features(t), LABELS.index(y)) for t, y in rows]
        self.w = {c: {} for c in LABELS}
        for ep in range(epochs):
            rng.shuffle(data)
            step = lr / (1 + 0.05 * ep)
            for f, y in data:
                z = [sum(self.w[c].get(k, 0.0) * v for k, v in f.items()) for c in LABELS]
                p = _softmax(z)
                for i, c in enumerate(LABELS):
                    g = p[i] - (1.0 if i == y else 0.0)
                    wc = self.w[c]
                    for k, v in f.items():
                        wc[k] = wc.get(k, 0.0) * (1 - step * l2) - step * g * v
        return self

    def to_json(self) -> dict:
        return {"labels": LABELS, "weights": {c: {k: round(v, 4) for k, v in w.items() if abs(v) > 1e-3}
                                              for c, w in self.w.items()}}


_CACHE: dict = {}


def load_model(path: Path = MODEL_PATH):
    if path in _CACHE:
        return _CACHE[path]
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        _CACHE[path] = IntentModel(raw["weights"])
    except (OSError, ValueError, KeyError):
        _CACHE[path] = None
    return _CACHE[path]


def load_rows(path: Path = TRAIN_PATH) -> list[tuple[str, str]]:
    return [(r["text"], r["intent"]) for r in json.loads(Path(path).read_text(encoding="utf-8"))]


def cross_validate(rows, k: int = 5, seed: int = 0, **fit_kw) -> float:
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    hit = 0
    for fold in range(k):
        test = {i for n, i in enumerate(idx) if n % k == fold}
        m = IntentModel().fit([rows[i] for i in idx if i not in test], seed=seed, **fit_kw)
        hit += sum(m.predict(rows[i][0])[0] == rows[i][1] for i in test)
    return hit / len(rows)


if __name__ == "__main__":
    rows = load_rows()
    print(f"{len(rows)} training examples, 5-fold CV accuracy {cross_validate(rows):.3f}")
    model = IntentModel().fit(rows)
    MODEL_PATH.write_text(json.dumps(model.to_json()), encoding="utf-8")
    print("saved", MODEL_PATH.name)
