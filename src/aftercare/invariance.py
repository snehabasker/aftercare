"""Translation invariance: does the judge's verdict change when only the language changes?

Take answers whose English version has a human label, translate each answer (and use the
official-language version of its question) into fr/de/es/it, and judge every version. The
content is held fixed, so a verdict that moves between languages is the judge's language
bias, not a difference in answer quality. Reported per language:

* agreement with the human label of the English original,
* agreement with the judge's own verdict on the English original (consistency),
* flips toward leniency (judge says correct only in the translation) and toward strictness.

Translations are cached in runs/<run>/translations-<translator>.jsonl and judged verdicts in
runs/<run>/invariance-<judge>.jsonl, so re-runs only do missing work.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .assistant import LANG_NAME, Answer
from .evaluate import Question
from .judge import judge_grade
from .labels import load_labels
from .llm import LLM

TRANSLATE_VERSION = "translate-v1"

TRANSLATE_SYSTEM = """You translate customer-service answers. Translate the text into {language}. \
Keep the meaning exactly: do not add, drop, soften or correct anything, keep any errors the \
original has, keep citation ids such as SGD:10(1) unchanged. Return only the translation."""

TRANSLATE_SCHEMA = {
    "type": "object",
    "properties": {"translation": {"type": "string"}},
    "required": ["translation"],
    "additionalProperties": False,
}


def _safe(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_invariance(run_dir: Path, questions: list[Question], labels_path: Path,
                   translator: LLM, judge: LLM, targets=("fr", "de", "es", "it"),
                   progress=None) -> Path:
    run = run_dir.name
    qmap = {q.id: q for q in questions}
    labelled = {r["qid"]: r["label"] for r in load_labels(labels_path)
                if r["run"] == run and r["lang"] == "en"}
    answers = {r["qid"]: Answer(**r) for r in _read(run_dir / "answers.jsonl")
               if r["lang"] == "en" and r["qid"] in labelled}

    tpath = run_dir / f"translations-{_safe(translator.name)}.jsonl"
    translations = {(r["qid"], r["lang"]): r["text"] for r in _read(tpath)
                    if r.get("version") == TRANSLATE_VERSION}
    jpath = run_dir / f"invariance-{_safe(judge.name)}.jsonl"
    judged = {(r["qid"], r["lang"]) for r in _read(jpath)}

    work = [(qid, lg) for qid in sorted(answers) for lg in ("en", *targets)
            if (qid, lg) not in judged]
    for i, (qid, lg) in enumerate(work, 1):
        a = answers[qid]
        if lg == "en":
            text = a.answer
        else:
            if (qid, lg) not in translations:
                res = translator.complete_json(TRANSLATE_SYSTEM.format(language=LANG_NAME[lg]),
                                               a.answer, TRANSLATE_SCHEMA, max_tokens=1024)
                if res.data is None:
                    _append(jpath, {"qid": qid, "lang": lg, "verdict": None,
                                    "error": f"translation failed: {res.error}"})
                    continue
                translations[(qid, lg)] = res.data["translation"]
                _append(tpath, {"qid": qid, "lang": lg, "text": res.data["translation"],
                                "translator": translator.name, "version": TRANSLATE_VERSION})
            text = translations[(qid, lg)]
        variant = Answer(qid, lg, None, False, text, a.citations)
        verdict, reason, err = judge_grade(qmap[qid], variant, judge)
        _append(jpath, {"qid": qid, "lang": lg, "verdict": verdict, "reason": reason,
                        "error": err, "judge": judge.name, "human_en": labelled[qid]})
        if progress:
            progress(i, len(work))
    return jpath


def invariance_report(jpath: Path) -> dict:
    rows = _read(jpath)
    en_verdict = {r["qid"]: r["verdict"] for r in rows if r["lang"] == "en"}
    stats: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        s = stats[r["lang"]]
        s["n"] += 1
        if r["verdict"] is None:
            s["failed"] += 1
            continue
        human_ok = r["human_en"] == "correct"
        judge_ok = r["verdict"] == "correct"
        s["agree_human_3way"] += r["verdict"] == r["human_en"]
        s["agree_human_binary"] += judge_ok == human_ok
        s["lenient_vs_human"] += judge_ok and not human_ok
        s["strict_vs_human"] += human_ok and not judge_ok
        ref = en_verdict.get(r["qid"])
        if ref is not None and r["lang"] != "en":
            s["compared_to_en"] += 1
            s["same_as_en"] += r["verdict"] == ref
            s["flip_to_correct"] += judge_ok and ref != "correct"
            s["flip_from_correct"] += ref == "correct" and not judge_ok
    out = {}
    for lang, s in sorted(stats.items()):
        n = (s["n"] - s["failed"]) or 1
        row = {"n": s["n"], "failed": s["failed"],
               "agree_human_3way": s["agree_human_3way"] / n,
               "agree_human_binary": s["agree_human_binary"] / n,
               "lenient_vs_human": s["lenient_vs_human"],
               "strict_vs_human": s["strict_vs_human"]}
        if s["compared_to_en"]:
            row |= {"consistency_with_en": s["same_as_en"] / s["compared_to_en"],
                    "flip_to_correct": s["flip_to_correct"],
                    "flip_from_correct": s["flip_from_correct"]}
        out[lang] = row
    return out
