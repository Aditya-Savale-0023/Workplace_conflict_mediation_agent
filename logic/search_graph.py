from collections import deque

ARGUMENT = {"asserted", "supports", "contradicts"}


class KnowledgeGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = []

    def add_node(self, node_id, kind, text="", **attrs):
        self.nodes[node_id] = {"kind": kind, "text": text, **attrs}

    def add_edge(self, src, relation, dst):
        self.edges.append((src, relation, dst))

    @classmethod
    def from_scenario(cls, scenario):
        g = cls()
        people = {}
        for role in ("employee", "manager", "team_representative", "hr"):
            profile = scenario.get(role)
            if profile:
                pid = f"P_{role}"
                people[role] = pid
                g.add_node(pid, "person", profile.get("name", role.title()), role=role)
        if "employee" in people and "manager" in people:
            g.add_edge(people["employee"], "workplace_relationship", people["manager"])
        for f in scenario.get("facts", []):
            kind = "communication" if any(k in str(f.get("source", "")).lower() for k in ("chat", "email", "message", "communication")) else "event"
            g.add_node(f["id"], "fact", f["text"], day=f.get("day", 0), source=f.get("source"), layer=kind)
            g.add_node(f"EV_{f['id']}", kind, f["text"], day=f.get("day", 0), source=f.get("source"))
            g.add_edge(f["id"], "describes_event", f"EV_{f['id']}")
        for c in scenario.get("claims", []):
            g.add_node(c["id"], "claim", c["text"], by=c["by"], layer="argument")
            if c.get("by") in people:
                g.add_edge(people[c["by"]], "asserted", c["id"])
            for link in c.get("links", []):
                if link.get("fact") in g.nodes:
                    g.add_edge(link["fact"], link["relation"], c["id"])
        for i, cm in enumerate(scenario.get("commitments", [])):
            cid = f"K{i + 1}"
            g.add_node(cid, "commitment", cm["text"], by=cm["by"], to=cm["to"], verified=cm.get("verified", False))
            if cm.get("by") in people:
                g.add_edge(people[cm["by"]], "made_commitment", cid)
            if cm.get("to") in people:
                g.add_edge(cid, "commitment_to", people[cm["to"]])
        return g

    def neighbors(self, node_id, relations=None):
        out = [(rel, dst) for src, rel, dst in self.edges if src == node_id]
        out += [(rel, src) for src, rel, dst in self.edges if dst == node_id]
        return [(r, n) for r, n in out if relations is None or r in relations]

    def bfs(self, start, max_depth=3, relations=None):
        if start not in self.nodes:
            return []
        seen, queue, order = {start}, deque([(start, 0)]), []
        while queue:
            node, depth = queue.popleft()
            order.append((node, depth))
            if depth < max_depth:
                for _, nxt in self.neighbors(node, relations):
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt, depth + 1))
        return order

    def check_claim(self, claim_id):
        sup = [s for s, r, d in self.edges if d == claim_id and r == "supports"]
        con = [s for s, r, d in self.edges if d == claim_id and r == "contradicts"]
        if sup and con:
            return "mixed", sup + con
        if sup:
            return "supported", sup
        if con:
            return "contradicted", con
        return "unverified", []

    def related_claims(self, claim_id):
        found = self.bfs(claim_id, max_depth=2, relations=ARGUMENT - {"asserted"})
        return [n for n, d in found if d == 2 and self.nodes[n]["kind"] == "claim"]

    def facts_relied_on(self, role):
        found = self.bfs(f"P_{role}", max_depth=2, relations=ARGUMENT)
        return {n for n, _ in found if self.nodes[n]["kind"] == "fact"}

    def contested_facts(self):
        shared = self.facts_relied_on("employee") & self.facts_relied_on("manager")
        return sorted((f, self.nodes[f]["text"]) for f in shared)

    def timeline(self):
        facts = [(n["day"], i, n["text"]) for i, n in self.nodes.items() if n["kind"] == "fact"]
        return sorted(facts)

    def unverified_commitments(self):
        return [i for i, n in self.nodes.items() if n["kind"] == "commitment" and not n["verified"]]


def analyze_claims(state):
    g = KnowledgeGraph.from_scenario(state["scenario"])
    report = []
    for cid, node in g.nodes.items():
        if node["kind"] != "claim":
            continue
        status, ev = g.check_claim(cid)
        report.append({"id": cid, "by": node["by"], "claim": node["text"], "status": status,
                       "evidence": [g.nodes[e]["text"] for e in ev],
                       "shares_evidence_with": g.related_claims(cid)})
    return report
