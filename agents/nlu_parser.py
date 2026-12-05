import re

NEGATOR = re.compile(r"\b(?:not|no|never|none|nobody|no one|cannot|without|hardly|neither|nor)\b|n't\b")
CLAUSE_BREAK = re.compile(r"[.;,!?:]|\b(?:but|however|although|though|except|yet)\b")


def negated(text, start, window=4):
    before = text[:start]
    last = None
    for m in CLAUSE_BREAK.finditer(before):
        last = m
    clause = before[last.end():] if last else before
    clause = re.sub(r"\bnot only\b", "", clause)
    if re.search(r"\b(?:no one|nobody|none of)\b", clause):
        return True
    words = clause.split()[-window:]
    return bool(NEGATOR.search(" ".join(words)))


_OWN_NEGATION = r"(?:do not|don'?t|does not|doesn'?t|did not|didn'?t|not) (?:feel )?safe"
SAFETY = re.compile(
    r"harass\w*|discriminat\w*|assault\w*|abus\w*|bull(?:y|ied|ying)|hostile work\w*|unsafe|intimidat\w*"
    r"|humiliat\w*|retaliat\w*|stalk\w*|sexual(?:ly)? (?:misconduct|harass\w*|assault\w*|advance\w*|comment\w*)"
    r"|threaten(?:s|ed|ing)? (?:me|us|her|him|them)"
    r"|threaten(?:s|ed|ing)? to (?:fire|dismiss|sack|terminate|demote|punish|hurt|harm|expose|ruin|get rid of)\w*"
    r"|(?:fire|fired|dismiss\w*|demote\w*|punish\w*) me (?:if|for|because|after)\b[^.;!?]{0,30}(?:spoke|speak|complain|report|raise|refus)\w*"
    r"|(?:shout|yell|scream)(?:s|ed|ing)? at (?:me|us|her|him|them)"
    r"|afraid (?:to|of him|of her|of them)|scared|terrified|frightened"
    r"|touch\w* me|groped|inappropriate(?:ly)? (?:touch\w*|contact|comment\w*|message\w*)"
    r"|comments? on my (?:body|clothes|appearance)"
    r"|(?:grabb?(?:ed|ing|s)?|shov(?:ed|ing|es?)|slapp(?:ed|ing|s)?|punch(?:ed|ing|es)?|kick(?:ed|ing|s)?) (?:me|my|us|her|him|them)\b"
    r"|(?:blocked|blocking) (?:the|my) (?:door|way|exit)|wouldn'?t let me (?:leave|go|out)"
    r"|because of my (?:race|religion|gender|sex|age|accent|disability|ethnicity|nationality|sexuality|pregnancy|skin colou?r)"
    r"|remarks? about (?:how i look|my (?:looks|body|appearance|clothes|figure))"
    r"|\bfind (?:it |them |this |that )?(?:very |really |deeply |highly )?(?:inappropriate|threatening|intimidating|degrading)"
    r"|hostile (?:place|environment|office|atmosphere|workplace)|\bas (?:a )?punishment\b"
    r"|ridicul(?:ed|ing|es) (?:me|my|us)|\bi (?:get|am|was|keep getting) ridiculed|belittl(?:ed|ing|es) me|demean(?:ed|ing|s) (?:me|us)"
    r"|" + _OWN_NEGATION)
_OWN = re.compile(_OWN_NEGATION)


_HYPOTHETICAL = re.compile(r"\bif\b[^.;!?]*\b(?:were|had been|would|could|ever)\b|\bwould (?:tell|report|go to|raise)\b"
                           r"|\b(?:suppose|hypothetically|imagine|in case)\b")


def hypothetical(text, start):
    sentence_start = max(text.rfind(c, 0, start) for c in ".;!?") + 1
    sentence_end = min([i for i in (text.find(c, start) for c in ".;!?") if i != -1] or [len(text)])
    return bool(_HYPOTHETICAL.search(text[sentence_start:sentence_end]))


def detect_safety(text):
    t = (text or "").lower()
    terms, denied, hypo = [], [], []
    for m in SAFETY.finditer(t):
        if not _OWN.fullmatch(m.group()) and negated(t, m.start()):
            denied.append(m.group())
        elif hypothetical(t, m.start()):
            hypo.append(m.group())
        else:
            terms.append(m.group())
    return {"safety": bool(terms), "terms": terms, "negated": denied, "hypothetical": hypo,
            "unclear": bool(hypo) and not terms}


PATTERNS = [
    ("threat", r"\bor else\b|i'?ll (quit|resign|report you|make sure)|i will (quit|resign|report you)"
               r"|\bor\b.{0,30}\b(quit|resign|leave|leaving|escalate|complaint|complain|report)\b"
               r"|i will (go to|file|escalate|take this to)"),
    ("refuse", r"\bi refuse\b|cannot accept|can't accept|won't accept|not acceptable|no way|too much for me"
               r"|\bi (will not|won'?t|do not|don'?t|am not willing to|am not prepared to) (accept|agree|approve|take|do|work|go along)"
               r"|\b(?:can'?t|cannot|can not) (?:agree|approve|go along)"
               r"|\b(?:doesn'?t|does not|won'?t|will not|wouldn'?t) (?:work|be acceptable|be fair)"
               r"|\bnot (?:fair|workable)\b"
               r"|\bnot willing\b|\bi (decline|reject)\b|\bnot comfortable\b"),
    ("accept", r"\bi (?:fully |totally |can |do |will |hereby )?(?:agree|accept|approve)\b|that works|^\s*agreed\b"
               r"|sounds? (?:fair|good|reasonable)|works for me|(?:happy|fine|okay|ok) with\b"),
    ("disagree", r"\bi disagree\b|that'?s not (true|right|what)|that is (simply )?not (true|right|what)|not accurate"
                 r"|\bi never (said|promised|agreed)\b|\bi did not (say|promise|agree)\b|\bincorrect\b|that is (wrong|false)"),
    ("concession", r"\b(can|willing to|ready to) (compromise|adjust|flex|extend|give)\b|\bcompromise\b"
                   r"|meet (halfway|in the middle)|\bhalfway\b"
                   r"|\b(could|can|would be willing to|prepared to) (reduce|extend|adjust|cut|move|give)\b"),
    ("offer", r"\bi propose\b|\bi offer\b|\bi can take\b|\bi will take\b|\bi'?ll take\b"
              r"|how about|what if|\bi (suggest|recommend)\b|(let'?s|we could) (split|share|rotate)"),
    ("blame", r"too late|\bignored\b|your fault|\bblame\b|never listen|you always|you never"
              r"|\byou (keep|failed|interrupt|changed)\b|your responsibility|every time .* you\b"),
    ("promise", r"\bi promise\b|\bi commit\b|\bi will (finish|deliver|complete|send|share|provide|review|update|submit|prepare|check|fix)\b"),
    ("request", r"\bplease\b|\bi need\b|\bi want\b|could you|can you|i would like|can i get"),
]
NEGATABLE = {"accept", "concession", "offer", "blame", "promise"}
TARGETS = [
    ("deadline", r"deadline|due date|\bdays?\b"),
    ("budget", r"budget|cost|money|\$"),
    ("workload", r"workload|hours|overtime|tasks?\b|work\b"),
    ("recognition", r"recognition|credit|included"),
]
COMMIT = re.compile(r"\bi(?: will|'ll| promise to| promised to| can commit to| commit to)\s+(?P<action>[^.;,]+?)"
                    r"(?:\s+(?P<due>by [^.;,]+|within \d+ \w+|next \w+|in \d+ \w+|this \w+))?(?:[.;,]|$)")
POSITIVE = r"agree|thank|works|fair|appreciate|happy"
NEGATIVE = r"too late|ignored|refuse|unfair|harass|unsafe|angry|frustrat|blame"
CONDITION = re.compile(r"\b(?:only if|if|unless|provided(?: that)?|as long as|on condition that|hinges on|depends on|depending on|contingent (?:on|upon)|subject to|assuming|pending|so long as)\b (.+?)(?:[.;]|$)")
CONTRAST = re.compile(r"\b(?:but|however|although|though|except|while|whereas)\b|;")

WHOLE_PACKAGE = re.compile(r"\b(?:proposal|agreement|package|everything|complete|entire|whole|all (?:the )?terms|these terms|the terms)\b")
TERM_WORDS = {"budget": r"\bbudget\b|\bcost\b|\bmoney\b", "hours": r"\bhours?\b",
              "deadline": r"\bdeadline\b|\bdays?\b|\bdue date\b", "tasks": r"\btasks?\b"}

DEFAULT = {"intent": "unknown", "intent_source": "rules", "explicit_accept": False, "model_intent": None,
           "model_confidence": 0.0, "intents": [], "acceptance": "none", "has_concession": False,
           "accusation": False, "safety": False, "safety_terms": [], "safety_unclear": False, "target": None,
           "amount": None, "numbers": [], "whole_package": False, "terms_mentioned": [], "condition": None, "commitment": None, "sentiment": 0.0}


def _matches(name, pat, t):
    kept, dropped = [], []
    for m in re.finditer(pat, t):
        (dropped if name in NEGATABLE and negated(t, m.start()) else kept).append(m)
    return kept, dropped


def classify_acceptance(t):
    clauses, pos = [], 0
    for m in CONTRAST.finditer(t):
        clauses.append(t[pos:m.start()])
        pos = m.end()
    clauses.append(t[pos:])
    accept_pat = dict(PATTERNS)["accept"]
    refuse_pat = dict(PATTERNS)["refuse"]
    saw_accept = saw_other_no = conditional = False
    for i, c in enumerate(clauses):
        kept, dropped = _matches("accept", accept_pat, c)
        refused = bool(re.search(refuse_pat, c)) or bool(dropped)
        has_cond = bool(CONDITION.search(c))
        if kept and not refused:
            saw_accept = True
            conditional |= has_cond
        elif i > 0 and saw_accept and (re.match(r"\s*(?:only if|if|unless|as long as|provided|it (?:hinges|depends)|that (?:hinges|depends)|subject to|assuming|contingent)\b", c)
                                       or re.search(r"\b(?:must|should|needs? to|has to|have to)\b", c)):
            conditional = True
        elif refused or re.search(r"\bnot\b|n't\b|\bno\b", c):
            saw_other_no = True
    if not saw_accept:
        return "none"
    if saw_other_no:
        return "partial"
    return "conditional" if conditional else "full"


def rule_intents(text):
    try:
        t = (text or "").strip().lower()
        if not t:
            return dict(DEFAULT)
        safety = detect_safety(t)
        acceptance = classify_acceptance(t)
        found = ["harassment_claim"] if safety["safety"] else []
        for name, pat in PATTERNS:
            kept, dropped = _matches(name, pat, t)
            if name == "accept":
                if kept and acceptance == "full":
                    found.append("accept")
                elif kept:
                    found.append("concession")
                if dropped and "refuse" not in found:
                    found.append("refuse")
            elif kept:
                found.append(name)
        order = ["harassment_claim"] + [n for n, _ in PATTERNS]
        found = sorted(set(found), key=order.index)
        if acceptance in ("conditional", "partial") and found and found[0] in ("refuse", "accept"):
            found.remove(found[0]) if found[0] == "accept" else None
            if "concession" not in found:
                found.append("concession")
            found = sorted(set(found), key=order.index)
            if found[0] == "refuse" and acceptance == "partial":
                found.remove("refuse")
                found.insert(0, "concession")
        target = next((n for n, p in TARGETS if re.search(p, t)), None)
        numbers = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", t)]
        cond = CONDITION.search(t)
        cm = COMMIT.search(t)
        if found and found[0] in ("threat", "refuse") or re.search(r"\bi (will|'ll) not\b|\bi won'?t\b", t):
            cm = None
        pos = neg = 0
        for m in re.finditer(POSITIVE, t):
            if negated(t, m.start()):
                neg += 1
            else:
                pos += 1
        neg += len(re.findall(NEGATIVE, t))
        return {
            "intent": found[0] if found else "statement",
            "intent_source": "rules",
            "explicit_accept": bool(found and found[0] == "accept"),
            "intents": found,
            "acceptance": acceptance,
            "has_concession": "concession" in found or "accept" in found,
            "accusation": "blame" in found or "harassment_claim" in found,
            "safety": safety["safety"],
            "safety_terms": safety["terms"],
            "target": target,
            "amount": numbers[0] if numbers else None,
            "numbers": numbers,
            "whole_package": bool(WHOLE_PACKAGE.search(t)),
            "terms_mentioned": [k for k, p in TERM_WORDS.items() if re.search(p, t)],
            "safety_unclear": safety["unclear"],
            "condition": cond.group(1).strip() if cond else None,
            "commitment": ({"action": cm.group("action").strip(), "due": cm.group("due")} if cm else None),
            "sentiment": round(max(-1.0, min(1.0, (pos - neg) / 3)), 2),
        }
    except Exception:
        return dict(DEFAULT)


RULE_OWNED = {"harassment_claim", "threat", "refuse", "accept", "disagree"}
HARASSMENT_MODEL_MIN = 0.5


def extract_intents(text, use_model=True):
    r = rule_intents(text)
    if not use_model or r["intent"] == "unknown":
        return r
    try:
        from agents.nlu_model import load_model
        model = load_model()
        if model is None:
            return r
        label, conf = model.predict(text)
    except Exception:
        return r
    r["model_intent"], r["model_confidence"] = label, round(conf, 3)
    if r["intent"] in RULE_OWNED or r["acceptance"] in ("conditional", "partial"):
        return r
    sf = detect_safety((text or "").lower())
    if sf["negated"] or sf["hypothetical"]:
        return r
    if label == "harassment_claim" and conf < HARASSMENT_MODEL_MIN:
        return r
    if label != r["intent"]:
        r["intent_source"] = "model"
        r["intent"] = label
        r["intents"] = [label] + [i for i in r["intents"] if i != label]
        r["has_concession"] = label in ("concession", "accept")
        r["accusation"] = label in ("blame", "harassment_claim")
        if label == "harassment_claim":
            r["safety_unclear"] = True
        if label == "promise" and not r["commitment"]:
            cm = COMMIT.search((text or "").lower())
            if cm:
                r["commitment"] = {"action": cm.group("action").strip(), "due": cm.group("due")}
    return r
