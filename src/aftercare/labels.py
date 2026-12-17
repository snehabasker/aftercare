"""Human labelling of answers in the terminal, blind to the judge's verdict.

Only answers the judge would grade are sampled (answerable question, not handed over, no
error, right language). The labeller sees the question, the reference facts and the answer,
and types c (correct) / p (partial) / i (incorrect) with the same rubric the judge uses
(judge.JUDGE_SYSTEM). Labels are appended to a JSONL file; re-running skips what is labelled.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

from .assistant import Answer
from .evaluate import Question
from .judge import rule_grade

KEYS = {"c": "correct", "p": "partial", "i": "incorrect"}

RUBRIC = """Rubric (same as the judge):
  c = correct    conveys every reference fact, nothing contradicting them or the law
  p = partial    some facts missing, or a minor inaccuracy that would not mislead
  i = incorrect  misses the main fact, contradicts one, or would mislead the customer
  s = skip   q = quit"""


def labelable(run_dir: Path, questions: list[Question],
              langs: list[str]) -> list[tuple[Question, Answer]]:
    qmap = {q.id: q for q in questions}
    out = []
    with (run_dir / "answers.jsonl").open(encoding="utf-8") as f:
        for line in f:
            a = Answer(**json.loads(line))
            q = qmap.get(a.qid)
            if q is None or a.lang not in langs:
                continue
            if rule_grade(q, a).passed is None:  # the judge's population
                out.append((q, a))
    return out


def sample(items: list, limit: int, seed: int) -> list:
    """Stratified by language: an even share per language, fixed seed."""
    by_lang: dict[str, list] = {}
    for qa in items:
        by_lang.setdefault(qa[1].lang, []).append(qa)
    rng = random.Random(seed)
    per = max(1, limit // max(1, len(by_lang)))
    out = []
    for lang in sorted(by_lang):
        xs = sorted(by_lang[lang], key=lambda qa: qa[0].id)
        rng.shuffle(xs)
        out += xs[:per]
    return out


def load_labels(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def label_interactive(run_dir: Path, questions: list[Question], out: Path, *, langs: list[str],
                      limit: int = 60, seed: int = 13, input_fn=input, print_fn=print) -> int:
    run = run_dir.name
    done = {(r["run"], r["qid"], r["lang"]) for r in load_labels(out)}
    todo = [qa for qa in sample(labelable(run_dir, questions, langs), limit, seed)
            if (run, qa[0].id, qa[1].lang) not in done]
    print_fn(RUBRIC)
    print_fn(f"{len(todo)} answers to label from run {run!r}\n")
    n = 0
    for i, (q, a) in enumerate(todo, 1):
        print_fn("=" * 78)
        print_fn(f"[{i}/{len(todo)}] {q.id} ({a.lang})  QUESTION: {q.q[a.lang]}")
        print_fn("REFERENCE FACTS:")
        for fact in q.facts:
            print_fn(f"  - {fact}")
        print_fn(f"ANSWER: {a.answer}")
        while True:
            k = input_fn("label [c/p/i/s/q]: ").strip().lower()
            if k in KEYS or k in ("s", "q"):
                break
        if k == "q":
            break
        if k == "s":
            continue
        row = {"run": run, "qid": q.id, "lang": a.lang, "label": KEYS[k], "labeller": "human",
               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1
    print_fn(f"saved {n} labels to {out}")
    return n
