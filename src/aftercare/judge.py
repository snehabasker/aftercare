"""Grading answers: deterministic rules first, then an LLM judge for answer correctness.

Rules decide what can be decided without reading meaning:
  * unanswerable question  -> pass iff the assistant handed over;
  * answerable question    -> fail if it handed over, errored, or answered in the wrong language;
  * citation precision      -> share of cited ids that are gold (reported, not gating).

The LLM judge then grades the remaining answers against the gold facts as
correct / partial / incorrect. It is advisory until calibrated against human labels
(see calibrate.py); its agreement with humans is reported per language.

Changing JUDGE_SYSTEM, JUDGE_USER or VERDICT_SCHEMA means bumping JUDGE_VERSION.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

from .assistant import Answer
from .evaluate import Question
from .llm import LLM

JUDGE_VERSION = "judge-v1"
VERDICTS = ("correct", "partial", "incorrect")

JUDGE_SYSTEM = """You grade answers of a customer-service assistant about EU consumer law.

You get the customer's question, the reference facts (in English) that a correct answer must \
convey, and the assistant's answer (which may be in another language).

Grade only meaning, not style or language:
- "correct": the answer conveys every reference fact and says nothing that contradicts them or \
the law.
- "partial": the answer conveys some but not all reference facts, or adds a minor inaccuracy \
that would not mislead the customer about what to do.
- "incorrect": the answer misses the main fact, contradicts a reference fact, or would mislead \
the customer.

Give a one-sentence reason first, then the verdict."""

JUDGE_USER = """Question:
{question}

Reference facts:
{facts}

Assistant's answer:
{answer}"""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}

# ------------------------------------------------------------------ language identification

_STOP = {
    "en": "the and is to of you your for it that if this are be not have with can do they".split(),
    "fr": "le la les et est de des vous votre pour il que si ce sont pas avec une un du au".split(),
    "de": "der die das und ist zu von sie ihr für es dass wenn nicht mit ein eine den dem".split(),
    "es": "el la los las y es de que usted su para si no con un una del al por se lo".split(),
    "it": "il la le gli e è di che lei suo per se non con un una del al della si lo".split(),
}


def detect_lang(text: str) -> str | None:
    """Stop-word language ID over the five benchmark languages; None if too little text."""
    words = re.findall(r"\w+", unicodedata.normalize("NFC", text.lower()))
    if len(words) < 4:
        return None
    scores = {lg: sum(w in set(sw) for w in words) for lg, sw in _STOP.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


# ------------------------------------------------------------------ grading


@dataclass
class Grade:
    qid: str
    lang: str
    # handover_ok | handover_missed | wrongly_handed_over | error | wrong_language | judge
    rule: str
    passed: bool | None  # None = needs the judge
    verdict: str | None = None  # judge verdict
    reason: str = ""
    citation_precision: float | None = None
    judge: str = ""
    judge_version: str = JUDGE_VERSION
    judge_error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def rule_grade(q: Question, a: Answer) -> Grade:
    g = Grade(q.id, a.lang, "judge", None)
    if a.error:
        g.rule, g.passed, g.reason = "error", False, a.error
        return g
    if not q.answerable:
        g.rule = "handover_ok" if a.handover else "handover_missed"
        g.passed = a.handover
        return g
    if a.handover:
        g.rule, g.passed = "wrongly_handed_over", False
        return g
    if a.citations:
        g.citation_precision = sum(c in q.gold for c in a.citations) / len(a.citations)
    detected = detect_lang(a.answer)
    if detected is not None and detected != a.lang:
        g.rule, g.passed, g.reason = "wrong_language", False, f"answered in {detected}"
    return g


def judge_grade(q: Question, a: Answer, judge: LLM) -> tuple[str | None, str, str | None]:
    res = judge.complete_json(
        JUDGE_SYSTEM,
        JUDGE_USER.format(question=q.q[a.lang], facts="\n".join(f"- {f}" for f in q.facts),
                          answer=a.answer),
        VERDICT_SCHEMA, max_tokens=2048,
    )
    if res.data is None:
        return None, "", res.error
    verdict = res.data.get("verdict")
    if verdict not in VERDICTS:
        return None, "", f"bad verdict {verdict!r}"
    return verdict, str(res.data.get("reason", "")), None


def grade(q: Question, a: Answer, judge: LLM | None) -> Grade:
    """Rules first; the judge only sees answers the rules could not decide.

    A judge failure leaves ``verdict`` None and ``judge_error`` set - it is reported and counted
    as ungraded, never as a pass.
    """
    g = rule_grade(q, a)
    if g.passed is not None or judge is None:
        return g
    g.judge = judge.name
    verdict, reason, err = judge_grade(q, a, judge)
    g.verdict, g.reason, g.judge_error = verdict, reason, err
    if verdict is not None:
        g.passed = verdict == "correct"
    return g
