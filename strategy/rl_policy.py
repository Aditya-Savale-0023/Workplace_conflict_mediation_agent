import random

ACTIONS = ["summarize", "ask_clarification", "deescalate", "propose", "separate", "escalate"]
TRUST = ["L", "M", "H"]
PHASE_GROUP = {
    "private_interview": "early", "evidence_collection": "early", "clarify_interests": "early",
    "establish_rules": "early", "shared_summary": "early", "team_input": "early", "commitment_check": "early",
    "generate_compromise": "proposal", "joint_negotiation": "proposal",
}


def trust_bucket(t):
    return "L" if t < 0.35 else "M" if t < 0.6 else "H"


HARD_INTENTS = {"blame", "threat", "refuse", "disagree", "harassment_claim"}


def is_hostile(state):
    for item in reversed(state.get("extracted_intents", [])):
        if item.get("speaker") in ("employee", "manager"):
            return int(item.get("intent") in HARD_INTENTS or item.get("sentiment", 0) < -0.3)
    return 0


def open_issue(state):
    return int(any(c.get("status", "confirmed" if c.get("verified") else "unchecked") == "unchecked"
                   for c in state.get("scenario", {}).get("commitments", [])))


def state_key(state):
    t = min(state.get("trust_scores", {"x": 0.5}).values())
    return (trust_bucket(t), PHASE_GROUP.get(state.get("phase"), "late"), is_hostile(state), open_issue(state))


class MediationSim:

    def __init__(self, rng):
        self.rng = rng

    def reset(self):
        self.t, self.g, self.steps = self.rng.choice(TRUST), "early", 0
        self.h, self.o = self.rng.choice([0, 1]), self.rng.choice([0, 1])
        return (self.t, self.g, self.h, self.o)

    def step(self, a):
        r, done, agreed = -0.2, False, False
        i, rng = TRUST.index(self.t), self.rng
        if a == "deescalate":
            if self.h and rng.random() < .7: self.h, r = 0, r + .8
            if i == 0 and rng.random() < .7: i, r = 1, r + 1.0
            elif i == 1 and rng.random() < .3: i, r = 2, r + .5
            elif i == 2: r -= .5
        elif a == "ask_clarification":
            if self.o and rng.random() < .6: self.o, r = 0, r + .7
            if self.g == "early" and i >= 1 and rng.random() < .5: self.g = "proposal"
            if rng.random() < .3 and i < 2: i, r = i + 1, r + .3
        elif a == "summarize":
            if self.g == "early" and rng.random() < (.6 if i else .2): self.g = "proposal"
        elif a == "separate":
            if i == 0 and rng.random() < .5: i, r = 1, r + .5
            else: r -= .5
        elif a == "propose":
            if self.g != "proposal": r -= 3
            elif self.o: r -= 3
            elif i == 2 and rng.random() < (.4 if self.h else .85): r, done, agreed = r + 10, True, True
            elif i == 1 and rng.random() < (.2 if self.h else .5): r, done, agreed = r + 10, True, True
            elif i == 0: r = r - 5
            else: r, i = r - 1, max(0, i - 1)
        elif a == "escalate":
            r, done = r - 4, True
        if a != "deescalate" and i == 0 and rng.random() < .15:
            self.h = 1
        self.t = TRUST[i]
        self.steps += 1
        if self.steps >= 15 and not done:
            r, done = r - 2, True
        return (self.t, self.g, self.h, self.o), r, done, agreed


class RLAgent:
    def __init__(self, episodes=4000, alpha=0.2, gamma=0.95, epsilon=0.2, seed=0, train=True):
        self.q, self.alpha, self.gamma, self.epsilon = {}, alpha, gamma, epsilon
        self.rng = random.Random(seed)
        if train:
            self.train(episodes)

    def _row(self, s):
        return self.q.setdefault(s, {a: 0.0 for a in ACTIONS})

    def train(self, episodes):
        sim = MediationSim(self.rng)
        for _ in range(episodes):
            s, done = sim.reset(), False
            while not done:
                row = self._row(s)
                a = self.rng.choice(ACTIONS) if self.rng.random() < self.epsilon else max(ACTIONS, key=row.get)
                s2, r, done, _ = sim.step(a)
                target = r + (0 if done else self.gamma * max(self._row(s2).values()))
                row[a] += self.alpha * (target - row[a])
                s = s2

    def choose_action(self, state):
        row = self._row(state_key(state))
        allowed = [a for a in ACTIONS if a != "escalate" or state.get("safety_flag")]
        return max(allowed, key=row.get)

    def greedy_for_key(self, key):
        return max(ACTIONS, key=self._row(key).get)


def _evaluate(policy_fn, episodes, seed=1):
    sim = MediationSim(random.Random(seed))
    total, agreed_n = 0.0, 0
    for _ in range(episodes):
        s, done, ep = sim.reset(), False, 0.0
        while not done:
            s, r, done, agreed = sim.step(policy_fn(s))
            ep += r
        total += ep
        agreed_n += agreed
    return {"avg_reward": round(total / episodes, 2), "agreement_rate": round(agreed_n / episodes, 3)}


def compare_with_baselines(agent, episodes=1000):
    rng = random.Random(7)
    cycle = {"i": 0}

    def scripted(_s):
        a = ["summarize", "ask_clarification", "propose"][cycle["i"] % 3]
        cycle["i"] += 1
        return a
    def hand_rule(s):
        trust, group, hostile, open_ = s
        if hostile:
            return "deescalate"
        if open_:
            return "ask_clarification"
        return "summarize" if group == "early" else "propose"

    return {
        "q_learning": _evaluate(agent.greedy_for_key, episodes),
        "hand_written_rule": _evaluate(hand_rule, episodes),
        "always_propose": _evaluate(lambda s: "propose", episodes),
        "always_summarize": _evaluate(lambda s: "summarize", episodes),
        "scripted_cycle": _evaluate(scripted, episodes),
        "random": _evaluate(lambda s: rng.choice(ACTIONS), episodes),
    }
