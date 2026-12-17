"""How far can the LLM judge be trusted? Agreement with human labels, per language.

Reported for each judge: exact 3-way agreement, Cohen's kappa (3-way and binary
correct-vs-not), the confusion matrix, and how often the judge is *more lenient* than the human
(judge says correct, human does not) - the error that would let a bad model ship.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .judge import VERDICTS
from .labels import load_labels


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    if not a or len(a) != len(b):
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """pairs = [(human, judge)]."""
    h = [p[0] for p in pairs]
    j = [p[1] for p in pairs]
    hb = [x == "correct" for x in h]
    jb = [x == "correct" for x in j]
    confusion = {hv: {jv: sum(1 for x, y in pairs if x == hv and y == jv) for jv in VERDICTS}
                 for hv in VERDICTS}
    n = len(pairs)
    return {
        "n": n,
        "exact_agreement": sum(x == y for x, y in pairs) / n if n else None,
        "kappa_3way": cohen_kappa(h, j),
        "binary_agreement": sum(x == y for x, y in zip(hb, jb, strict=True)) / n if n else None,
        "kappa_binary": cohen_kappa([str(x) for x in hb], [str(x) for x in jb]),
        "judge_more_lenient": sum(1 for x, y in zip(hb, jb, strict=True) if y and not x),
        "judge_stricter": sum(1 for x, y in zip(hb, jb, strict=True) if x and not y),
        "human_pass_rate": sum(hb) / n if n else None,
        "judge_pass_rate": sum(jb) / n if n else None,
        "confusion_human_rows_judge_cols": confusion,
    }


def calibration_report(labels_path: Path, grades_paths: list[Path]) -> dict:
    labels = {(r["run"], r["qid"], r["lang"]): r["label"] for r in load_labels(labels_path)}
    report: dict = {}
    for gp in grades_paths:
        run = gp.parent.name
        judge = None
        pairs_by_lang: dict[str, list[tuple[str, str]]] = defaultdict(list)
        disagreements = []
        missing = 0
        with gp.open(encoding="utf-8") as f:
            for line in f:
                g = json.loads(line)
                key = (run, g["qid"], g["lang"])
                if key not in labels:
                    continue
                judge = judge or g.get("judge")
                if g.get("verdict") is None:
                    missing += 1  # judge failed on a labelled item: shown, not dropped silently
                    continue
                pair = (labels[key], g["verdict"])
                pairs_by_lang[g["lang"]].append(pair)
                pairs_by_lang["all"].append(pair)
                if pair[0] != pair[1]:
                    disagreements.append({"qid": g["qid"], "lang": g["lang"], "human": pair[0],
                                          "judge": pair[1], "judge_reason": g.get("reason", "")})
        report[f"{run}:{judge}"] = {
            "by_lang": {lang: agreement(p) for lang, p in sorted(pairs_by_lang.items())},
            "judge_failed_on_labelled": missing,
            "disagreements": disagreements,
        }
    return report
