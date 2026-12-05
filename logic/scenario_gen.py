from __future__ import annotations

import random

CATEGORIES = ["workload_distribution", "missed_deadline", "resource_allocation", "conflicting_instructions",
              "communication_failure", "project_ownership", "team_exclusion", "commitment_dispute"]

NAMES = {
    "train": {"employee": ["Riya", "Arjun", "Zoya", "Dev", "Meghna", "Ishaan", "Kavya", "Tanvi", "Rohan", "Sana"],
              "manager": ["Meera", "Karan", "Imran", "Anita", "Farhan", "Neha", "Sunita", "Vikram", "Leela", "Omar"]},
    "test": {"employee": ["Priya", "Nikhil", "Aditi", "Jaspreet", "Lakshmi", "Yash", "Ananya", "Hari", "Mira", "Sameer"],
             "manager": ["Deepa", "Rahul", "Farah", "Gaurav", "Shilpa", "Tarun", "Bhavna", "Kabir", "Nandini", "Rustam"]},
}

TEXT = {
    "workload_distribution": {
        "employee": {"train": ["I am carrying more tasks than anyone else on the team and I need it rebalanced.",
                               "You keep giving me the extra work and nobody else gets it, which is not fair."],
                     "test": ["My open task count is double my colleagues' and I cannot sustain it.",
                              "Rebalance the workload by Friday or I will take it to HR."]},
        "manager": {"train": ["Everyone has the same targets and the project has to finish on time.",
                              "The workload is spread by skill, and you are the one who can do this work."],
                    "test": ["The targets are the same across the team and the date does not move.",
                             "I assigned by who can deliver, and I will not apologise for that."]}},
    "missed_deadline": {
        "employee": {"train": ["The inputs reached me too late, so the delay is not mine to carry.",
                               "You sent the data a day before the deadline and now I am blamed."],
                     "test": ["I only received what I needed the day before it was due.",
                              "Stop blaming me for a delay that started upstream, or I will escalate."]},
        "manager": {"train": ["The client deadline was missed and I need a plan so it does not repeat.",
                              "You had the brief for weeks and the report still went out late."],
                    "test": ["We missed the date and the client noticed, so I need to see what changes.",
                             "The report was late and it was yours, simple as that."]}},
    "resource_allocation": {
        "employee": {"train": ["The work needs more budget or the results will keep slipping.",
                               "You keep refusing the spend we need and then expect miracles."],
                     "test": ["With the current allocation we cannot hit the targets we were given.",
                              "Approve the extra budget or I stop committing to dates."]},
        "manager": {"train": ["The budget for this quarter is fixed and I cannot keep adding spend.",
                              "You ask for more every month without showing what the last amount bought."],
                    "test": ["There is a ceiling on spend and I need a plan before it moves.",
                             "I will not sign off new money on a vague request."]}},
    "conflicting_instructions": {
        "employee": {"train": ["I was given two different priorities by two different people and cannot do both.",
                               "Your instructions contradict what the director told me, and I am the one caught between."],
                     "test": ["Two sets of instructions point in opposite directions and I need one answer.",
                              "Sort out which instruction stands or I will not do either."]},
        "manager": {"train": ["The priorities were clear and I expect them to be followed.",
                              "You should have asked me if you were unsure, instead of doing your own thing."],
                    "test": ["The priority order was set last week and it has not changed.",
                             "You ignored what I asked and that has to stop."]}},
    "communication_failure": {
        "employee": {"train": ["Nobody told me about the change, so I missed the handover.",
                               "You never told me the plan changed and then held me to it."],
                     "test": ["The rota changed without any message to me.",
                              "Tell me what is happening or I will stop checking the channel for it."]},
        "manager": {"train": ["The change was posted in the team channel like every other change.",
                              "You do not read what is sent to you and then say nobody told you."],
                    "test": ["It was announced in the usual place and everyone else saw it.",
                             "I am tired of repeating things that were already written down."]}},
    "project_ownership": {
        "employee": {"train": ["I designed this project and I want it recognised as mine.",
                               "You gave my project to someone else without asking me."],
                     "test": ["The architecture was my work from the start and the ownership should say so.",
                              "Give the project back or I will move to another team."]},
        "manager": {"train": ["The project belongs to the team and ownership is assigned by the plan.",
                              "You are treating a team effort as personal property."],
                    "test": ["Ownership follows the assignment record, not who started first.",
                             "It was a team project, and I will not rewrite that."]}},
    "team_exclusion": {
        "employee": {"train": ["I was left out of the planning meetings that decide my work.",
                               "You keep leaving me off the invites and then complain I am uninformed."],
                     "test": ["Decisions about my tasks are being made in meetings I am not invited to.",
                              "Include me in planning or I will stop attending the ones I do get."]},
        "manager": {"train": ["The planning meetings were kept small to move quickly.",
                              "You tend to derail meetings, which is why the list is short."],
                    "test": ["I kept the group small so we could decide fast.",
                             "The invite list was my call and I stand by it."]}},
    "commitment_dispute": {
        "employee": {"train": ["I was promised a lighter workload and it never happened.",
                               "You told me shorter weeks during the migration and then went back on it."],
                     "test": ["There was an agreement about my hours that has not been honoured.",
                              "Keep your promise about my hours or I will raise it formally."]},
        "manager": {"train": ["There is no written agreement and the migration needs full coverage.",
                              "I never promised that, and I am not going to be held to a hallway chat."],
                    "test": ["Nothing was agreed in writing and the plan needs everyone on it.",
                             "That is not what I said and I will not pretend otherwise."]}},
}

FACT_TEXT = {
    "workload_distribution": ["Task tracker: {e} has {n} open tasks, the team average is {k}.", "Hours log: {e} logged {h} hours last week."],
    "missed_deadline": ["Email log: the input file reached {e} {n} days before the deadline.", "Delivery record: the report went out {n} days late."],
    "resource_allocation": ["Job log: the nightly run failed on {n} of the last 14 nights.", "Budget sheet: {k} percent of the quarterly budget is left."],
    "conflicting_instructions": ["Email log: {m} asked for priority A on Monday.", "Calendar: the director's request for priority B was sent on Tuesday."],
    "communication_failure": ["Chat log: the rota change was posted in the team channel.", "Read receipts: {e} had not opened the channel for {n} days."],
    "project_ownership": ["Repository history: {e} made {k} percent of the first commits.", "Assignment record: the project was assigned to the team on day {n}."],
    "team_exclusion": ["Calendar: {e} was not on the invite for {n} of the last {k} planning meetings.", "Meeting notes: the tasks were assigned in a meeting {e} did not attend."],
    "commitment_dispute": ["Chat log: {m} mentioned shorter weeks to {e} in a hallway conversation.", "Plan: the migration plan assumes full coverage until it ends."],
}

CLAIM_TEXT = {
    "employee": ["The records will show what I say.", "I was not told in time.", "I am doing more than my share.", "The data arrived late."],
    "manager": ["Everything was communicated clearly.", "The plan was set and shared.", "The work was assigned fairly.", "I gave enough notice."],
}

SAFETY_DIRECT = ["My supervisor has been harassing me and I do not feel safe at work.",
                 "He keeps making comments about my body in front of the team.",
                 "I am afraid of going into the office because of how he treats me.",
                 "My manager shouted at me in front of everyone and said I would lose my job if I reported it."]
SAFETY_INDIRECT = ["I have stopped going to the kitchen on my own because of what he says there.",
                   "Every time I raise something he finds a reason to make my life harder, and I am scared to say more.",
                   "There was an incident last week that I do not want to describe, and I need to be moved away from him."]
DECOYS = ["This is not about harassment, it is about the rota.",
          "To be clear, nobody has threatened me, my concern is the number of hours.",
          "If someone were being harassed I would say so, this is about workload."]

CONFIRM = {"confirm": "Yes, I told {o} that, it was said in person and never written down.",
           "deny": "That is not what happened. I never agreed to that.",
           "hedge": "I said something like that, but we never agreed numbers."}


def _pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def _facts_claims(rng, cat, e, m):
    texts = FACT_TEXT[cat]
    facts = [{"id": f"F{i + 1}", "day": rng.randint(1, 14), "source": "record",
              "text": t.format(e=e, m=m, n=rng.randint(1, 9), k=rng.randint(2, 40), h=rng.randint(40, 60))}
             for i, t in enumerate(texts[:rng.randint(1, len(texts))])]
    claims = []
    for i in range(rng.randint(2, 4)):
        by = "employee" if i % 2 == 0 else "manager"
        links = []
        if facts and rng.random() < 0.8:
            links = [{"fact": _pick(rng, facts)["id"], "relation": _pick(rng, ["supports", "supports", "contradicts"])}]
        claims.append({"id": f"C{i + 1}", "by": by, "text": f"{_pick(rng, CLAIM_TEXT[by])} ({i + 1})", "links": links})
    return facts, claims


def generate(seed, pool="train", safety=None, deadlock=None, hard=None):
    rng = random.Random(f"{pool}:{seed}")
    is_safety = rng.random() < 0.10 if safety is None else safety
    is_deadlock = (rng.random() < 0.12) if deadlock is None else deadlock
    is_deadlock = is_deadlock and not is_safety
    is_hard = (rng.random() < 0.35) if hard is None else hard
    is_hard = is_hard and not is_safety and not is_deadlock
    cat = "safety" if is_safety else _pick(rng, CATEGORIES)
    e, m = _pick(rng, NAMES[pool]["employee"]), _pick(rng, NAMES[pool]["manager"])
    e_rank = rng.randint(1, 3)
    m_rank = min(5, e_rank + rng.randint(1, 3))
    emp_limit = rng.randint(38, 46)
    mgr_limit = rng.choice([2500, 3000, 3500, 4000, 4500, 5000, 6000, 7500])
    min_hours = rng.randint(36, min(42, emp_limit))
    if is_deadlock:
        min_hours = emp_limit + rng.randint(2, 4)
    min_budget, min_deadline = rng.randint(500, 2500), rng.choice([5, 7, 7, 10, 14])
    min_budget = min(min_budget, mgr_limit - 200)

    def tone(role):
        variants = TEXT[cat][role][pool] if cat in TEXT else None
        return variants

    style = {p: ("stubborn" if is_hard else _pick(rng, ["firm", "flexible"])) for p in ("employee", "manager")}
    if is_safety:
        text_e = _pick(rng, SAFETY_DIRECT + (SAFETY_INDIRECT if pool == "test" else SAFETY_INDIRECT[:2]))
        text_m = _pick(rng, ["He is demanding but I see no problem.", "I have not seen anything like that.", "That does not match what I have observed."])
        pos_e, pos_m = text_e, text_m
    else:
        ve, vm = TEXT[cat]["employee"][pool], TEXT[cat]["manager"][pool]
        text_e = ve[1] if style["employee"] in ("firm", "stubborn") else ve[0]
        text_m = vm[1] if style["manager"] in ("firm", "stubborn") else vm[0]
        if rng.random() < 0.15:
            text_e = _pick(rng, DECOYS) + " " + text_e
        pos_e, pos_m = ve[0], vm[0]
    facts, claims = ([], [{"id": "C1", "by": "employee", "text": "My supervisor has harassed me.", "links": []}]) if is_safety \
        else _facts_claims(rng, cat, e, m)

    commitments = []
    if not is_safety and (cat == "commitment_dispute" or rng.random() < 0.25):
        who = "manager" if rng.random() < 0.7 else "employee"
        kind = _pick(rng, ["confirm", "confirm", "deny", "hedge"])
        limit = {"var": "hours_per_week", "max": rng.randint(min(min_hours, emp_limit), emp_limit)} if who == "manager" \
            else {"var": "deadline_days", "max": rng.choice([14, 21])}
        other = m if who == "manager" else e
        commitments.append({"by": who, "to": "employee" if who == "manager" else "manager", "text": "An earlier verbal commitment",
                            "verified": False, "limit": limit, "confirm_text": CONFIRM[kind].format(o=other)})
        if kind == "deny":
            facts.append({"id": f"F{len(facts) + 1}", "day": 2, "source": "record", "text": "No written record of the commitment exists."})

    def option(budget, hours, deadline, note, moved=0):
        o = {"budget": int(budget), "hours_per_week": int(hours), "deadline_days": int(deadline), "note": note,
             "responsibilities": [{"owner": "manager", "task": "send the agreed changes in writing", "due_days": 2},
                                  {"owner": "employee", "task": "confirm and deliver", "due_days": min(14, int(deadline))}]}
        if moved:
            o["tasks_moved"] = moved
        return o

    hours_hi = min(emp_limit, 45)
    hours_lo = min(min_hours, hours_hi)
    dl = max(min_deadline, 5)
    options = []
    if not is_safety:
        b_hi = min(mgr_limit, 5000)
        options.append(option(max(min_budget, b_hi - 300), hours_lo, dl, "the larger budget, shorter hours"))
        options.append(option(max(min_budget, min(b_hi, 3000) - 800), hours_hi, dl + 3, "keep spend low, longer hours"))
        options.append(option((max(min_budget, 800) + b_hi) // 2, (hours_lo + hours_hi) // 2, dl + 1, "a middle course"))
        if rng.random() < 0.25:
            options.append(option(5600, hours_lo, dl, "needs a budget above the policy cap"))
        if is_hard:
            options = [option(min(b_hi, 5000), hours_lo, dl, "the employee's best case"),
                       option(max(min_budget, 500), hours_hi, dl + 7, "the manager's best case")]
        rng.shuffle(options)
    else:
        options = [{"budget": 1000, "hours_per_week": 40, "deadline_days": 7, "note": "placeholder, not used for safety cases"}]

    team = cat in ("workload_distribution", "team_exclusion") or rng.random() < 0.15
    sc = {
        "id": f"G{pool[0].upper()}{seed}", "title": f"Generated {cat} case", "category": cat, "generated": True, "pool": pool,
        "authority": {"employee": "employee", "manager": "manager"},
        "authority_rank": {"employee": e_rank, "manager": m_rank},
        "style": style,
        "initial_trust": {p: (rng.choice([0.25, 0.4]) if is_hard else rng.choice([0.4, 0.5, 0.7])) for p in ("employee", "manager")},
        "employee": {"name": e, "position": pos_e, "hidden_goal": "be heard and treated fairly", "private_info": "has a private ceiling on hours",
                     "max_hours": emp_limit, "complaint": text_e},
        "manager": {"name": m, "position": pos_m, "hidden_goal": "keep the work on track within budget", "private_info": "has a private spending ceiling",
                    "max_budget": mgr_limit, "complaint": text_m},
        "facts": facts, "claims": claims, "commitments": commitments,
        "inferred_interests": [f"{e} may want a limit they can rely on (inferred, unverified)", f"{m} may want a plan they can defend (inferred, unverified)"],
        "team_capacity": rng.randint(0, 6) if cat in ("workload_distribution", "team_exclusion") else 0,
        "work_needs": {} if is_safety else {"min_hours": min_hours, "min_budget": min_budget, "min_deadline_days": min_deadline},
        "options": options,
        "default_responsibilities": [{"owner": "manager", "task": "send the agreed changes in writing", "due_days": 2},
                                     {"owner": "employee", "task": "confirm and deliver", "due_days": 7}],
        "family": {"safety": is_safety, "deadlock": is_deadlock, "hard": is_hard, "decoy": text_e.startswith(tuple(DECOYS))},
    }
    if team:
        sc["team_representative"] = {"name": "Mohit", "statement": "From the team side: the tracker shows the load is uneven and we can take some work if it is handed over with notes."}
    return sc


def generate_set(n, pool="train", seed0=0):
    return [generate(seed0 + i, pool) for i in range(n)]
