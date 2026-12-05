import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Action:
    name: str
    pre: frozenset
    add: frozenset
    delete: frozenset = frozenset()


def _a(name, pre, add):
    return Action(name, frozenset(pre), frozenset(add))


ACTIONS = [
    _a("private_interview_employee", [], ["employee_interviewed"]),
    _a("private_interview_manager", [], ["manager_interviewed"]),
    _a("collect_records", [], ["records_collected"]),
    _a("clarify_interests", ["employee_interviewed", "manager_interviewed"], ["interests_clarified"]),
    _a("establish_rules", ["employee_interviewed", "manager_interviewed"], ["rules_established"]),
    _a("identify_disputed_facts",
       ["records_collected", "employee_interviewed", "manager_interviewed"], ["disputed_facts_identified"]),
    _a("team_input", ["employee_interviewed", "manager_interviewed"], ["team_input_collected"]),
    _a("verify_commitments", ["disputed_facts_identified"], ["commitments_verified"]),
    _a("present_summary",
       ["disputed_facts_identified", "interests_clarified", "rules_established", "team_input_collected"],
       ["summary_presented"]),
    _a("generate_compromises", ["summary_presented", "commitments_verified"], ["compromises_generated"]),
    _a("joint_negotiation", ["compromises_generated", "rules_established"], ["agreement_proposed"]),
    _a("verify_constraints", ["agreement_proposed"], ["agreement_valid"]),
    _a("hr_review", ["agreement_valid"], ["hr_reviewed"]),
    _a("obtain_approval", ["agreement_valid", "hr_reviewed"], ["approved"]),
    _a("evaluator_audit", ["approved"], ["audited"]),
    _a("document_commitments", ["approved", "audited"], ["documented"]),
    _a("schedule_followup", ["documented"], ["followup_scheduled"]),
    _a("escalate_to_human", [], ["escalated"]),
]

ACTION_PHASE = {
    "private_interview_employee": "private_interview", "private_interview_manager": "private_interview",
    "collect_records": "evidence_collection", "identify_disputed_facts": "evidence_collection",
    "clarify_interests": "clarify_interests", "establish_rules": "establish_rules",
    "team_input": "team_input", "verify_commitments": "commitment_check", "hr_review": "hr_review",
    "present_summary": "shared_summary", "generate_compromises": "generate_compromise",
    "joint_negotiation": "joint_negotiation", "verify_constraints": "validate_agreement",
    "obtain_approval": "approval", "evaluator_audit": "audit", "document_commitments": "document_commitments",
    "schedule_followup": "follow_up", "escalate_to_human": "escalating",
}
ACTION_SPEAKERS = {
    "private_interview_employee": ["mediator", "employee"],
    "private_interview_manager": ["mediator", "manager"],
    "collect_records": ["mediator"], "clarify_interests": ["mediator"],
    "establish_rules": ["mediator"], "identify_disputed_facts": ["mediator"],
    "present_summary": ["mediator"], "generate_compromises": ["mediator"],
    "joint_negotiation": ["employee", "manager"], "verify_constraints": ["mediator"],
    "team_input": ["mediator", "team_representative"], "verify_commitments": ["mediator", "manager"],
    "hr_review": ["hr"], "obtain_approval": ["manager"], "evaluator_audit": ["evaluator"], "document_commitments": ["mediator"],
    "schedule_followup": ["mediator"], "escalate_to_human": ["mediator"],
}

GOAL = frozenset(["followup_scheduled"])
ESCALATE_GOAL = frozenset(["escalated"])
FAIL_EVENTS = {"csp_invalid", "proposal_rejected", "hr_rejected", "commitment_pending"}
ESCALATE_EVENTS = {"safety_flag", "deadlock", "audit_failed"}
ESCALATION_REASON = {"safety_flag": "safety", "deadlock": "deadlock", "audit_failed": "audit"}
_AFTER_PROPOSAL = ["compromises_generated", "agreement_proposed", "agreement_valid", "hr_reviewed", "approved"]
EVENT_RETRACTS = {
    "new_evidence": ["disputed_facts_identified", "summary_presented"] + _AFTER_PROPOSAL,
    "proposal_rejected": _AFTER_PROPOSAL,
    "csp_invalid": _AFTER_PROPOSAL,
    "hr_rejected": _AFTER_PROPOSAL,
    "trust_collapsed": ["rules_established", "interests_clarified", "summary_presented"] + _AFTER_PROPOSAL,
}


class Planner:
    def __init__(self, policy_path=None, preset=(), commitment_party="manager"):
        path = Path(policy_path) if policy_path else BASE / "data" / "org_policies.json"
        try:
            self.policies = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.policies = {}
        self.facts = set(preset)
        self.commitment_party = commitment_party
        self.escalating = False
        self.escalation_reason = None
        self.current = None
        self.queue = []
        self.finished = False

    def plan(self, goal=GOAL):
        start = frozenset(self.facts)
        queue, seen = deque([(start, [])]), {start}
        while queue:
            facts, path = queue.popleft()
            if goal <= facts:
                return path
            for act in ACTIONS:
                if act.pre <= facts:
                    nxt = frozenset((facts - act.delete) | act.add)
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt, path + [act.name]))
        return None

    def _goal(self):
        return ESCALATE_GOAL if self.escalating else GOAL

    def _start_next(self):
        if self.current is None and not self.finished:
            steps = self.plan(self._goal())
            if steps:
                self.current, self.queue = steps[0], list(ACTION_SPEAKERS[steps[0]])
                if self.current == "verify_commitments":
                    self.queue[1] = self.commitment_party() if callable(self.commitment_party) else self.commitment_party
            else:
                self.finished = True

    def complete(self, name):
        act = next(a for a in ACTIONS if a.name == name)
        if not act.pre <= self.facts:
            raise ValueError(f"preconditions not met for {name}")
        self.facts = (self.facts - act.delete) | act.add

    def handle_event(self, event):
        if event in ESCALATE_EVENTS:
            self.escalating = True
            if event == "safety_flag" or self.escalation_reason is None:
                self.escalation_reason = ESCALATION_REASON[event]
        else:
            self.facts -= set(EVENT_RETRACTS.get(event, []))

    def get_next_speaker(self, state):
        self._start_next()
        if self.finished or self.current is None:
            return None
        state["current_action"] = self.current
        state["phase"] = ACTION_PHASE[self.current]
        state["current_speaker"] = self.queue[0]
        return self.queue[0]

    def check_transitions(self, state, events=()):
        events = list(events)
        failed = any(e in FAIL_EVENTS for e in events)
        if self.current and not failed:
            if self.queue:
                self.queue.pop(0)
            if not self.queue:
                self.complete(self.current)
                self.current = None
        for ev in events:
            self.handle_event(ev)
            self.current = None
        if "escalated" in self.facts:
            self.finished = True
            state["phase"], state["status"] = "escalated", "escalated"
            state["escalation_reason"] = self.escalation_reason
        elif GOAL <= self.facts and self.current is None:
            self.finished = True
            state["phase"], state["status"] = "resolved", "resolved"
        else:
            self._start_next()
            if self.current:
                state["phase"] = ACTION_PHASE[self.current]
        return state
