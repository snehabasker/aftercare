"""End-to-end runs: answer every (question, language), grade, summarise. Files, not a database:

runs/<name>/config.json    what produced the run (models, prompt versions, retrieval setting)
runs/<name>/answers.jsonl  one Answer per (question, language)
runs/<name>/grades-<judge>.jsonl  one Grade per answer, per judge
Re-running resumes: answers already on disk are not regenerated (pass fresh=True to redo).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from .assistant import PROMPT_VERSION, Answer, answer
from .corpus import LANGS
from .evaluate import Question
from .judge import JUDGE_VERSION, Grade, grade
from .llm import LLM
from .retrieval import Retriever


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_answers(run_dir: Path, questions: list[Question], llm: LLM, retriever: Retriever, *,
                router=None, langs: Iterable[str] = LANGS, setting: str = "mono",
                method: str = "hybrid", k: int = 5, fresh: bool = False,
                progress=None) -> list[Answer]:
    run_dir.mkdir(parents=True, exist_ok=True)
    langs = list(langs)
    config = {"llm": llm.name, "prompt_version": PROMPT_VERSION, "setting": setting,
              "method": method, "k": k, "langs": langs,
              "router": getattr(getattr(router, "embedder", None), "name", None)
              if router is not None else None,
              "questions": [q.id for q in questions]}
    cfg_path = run_dir / "config.json"
    path = run_dir / "answers.jsonl"
    if fresh and path.exists():
        path.unlink()
    if cfg_path.exists() and path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        changed = {k_: (old.get(k_), v) for k_, v in config.items()
                   if k_ not in ("questions", "langs") and old.get(k_) != v}
        if changed:
            raise ValueError(f"{run_dir} was produced with a different config {changed}; "
                             "use another run name or --fresh")
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    done = {(r["qid"], r["lang"]) for r in _read_jsonl(path)}
    todo = [(q, lg) for lg in langs for q in questions if (q.id, lg) not in done]
    intents: dict[tuple[str, str], str] = {}
    if router is not None and todo:
        preds = router.predict([q.q[lg] for q, lg in todo])
        intents = {(q.id, lg): p for (q, lg), (p, _) in zip(todo, preds, strict=True)}
    for i, (q, lg) in enumerate(todo):
        corpus_lang = lg if setting == "mono" else "en"
        a = answer(q.q[lg], lg, q.id, llm, retriever, intent=intents.get((q.id, lg)),
                   corpus_lang=corpus_lang, method=method, k=k)
        _append(path, a.to_dict())
        if progress:
            progress(i + 1, len(todo), a)
    return [Answer(**r) for r in _read_jsonl(path)]


def grades_path(run_dir: Path, judge_name: str) -> Path:
    safe = judge_name.replace("/", "_").replace(":", "_")
    return run_dir / f"grades-{safe}.jsonl"


TRANSIENT_ERRORS = ("ConnectError", "ReadTimeout", "ConnectTimeout", "RemoteProtocolError",
                    "HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")


def _transient(error: str | None) -> bool:
    return bool(error) and error.startswith(TRANSIENT_ERRORS)


def run_grades(run_dir: Path, questions: list[Question], judge: LLM | None, *,
               fresh: bool = False, progress=None) -> list[Grade]:
    qmap = {q.id: q for q in questions}
    answers = [Answer(**r) for r in _read_jsonl(run_dir / "answers.jsonl")]
    path = grades_path(run_dir, judge.name if judge else "rules")
    if fresh and path.exists():
        path.unlink()
    existing = _read_jsonl(path)
    stale = [r for r in existing if r.get("judge_version") != JUDGE_VERSION]
    if stale:
        raise ValueError(f"{path} has grades from another judge version; use --fresh")
    # transport failures (DNS, timeouts) are retried on the next run; model failures are kept
    keep = [r for r in existing if not _transient(r.get("judge_error"))]
    if len(keep) < len(existing):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep),
                        encoding="utf-8")
    done = {(r["qid"], r["lang"]) for r in keep}
    todo = [a for a in answers if a.qid in qmap and (a.qid, a.lang) not in done]
    for i, a in enumerate(todo):
        g = grade(qmap[a.qid], a, judge)
        _append(path, g.to_dict())
        if progress:
            progress(i + 1, len(todo), g)
    return [Grade(**r) for r in _read_jsonl(path)]


def summarize(questions: list[Question], answers: list[Answer], grades: list[Grade]) -> dict:
    """Per-language and overall metrics. Ungraded (judge error) answers count as not passed and
    are reported separately so a flaky judge cannot inflate the score."""
    qmap = {q.id: q for q in questions}
    amap = {(a.qid, a.lang): a for a in answers}
    by_lang: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for g in grades:
        if g.qid not in qmap:
            continue
        q, a = qmap[g.qid], amap.get((g.qid, g.lang))
        for key in (g.lang, "all"):
            s = by_lang[key]
            s["n"] += 1
            s["passed"] += bool(g.passed)
            if q.answerable:
                s["answerable"] += 1
                s["answerable_passed"] += bool(g.passed)
                s["partial"] += g.verdict == "partial"
                s["wrongly_handed_over"] += g.rule == "wrongly_handed_over"
                s["wrong_language"] += g.rule == "wrong_language"
                s["ungraded"] += g.rule == "judge" and g.verdict is None
                if g.citation_precision is not None:
                    s["cited"] += 1
                    s["citation_precision_sum"] += g.citation_precision
            else:
                s["unanswerable"] += 1
                s["handover_ok"] += bool(g.passed)
            s["errors"] += g.rule == "error"
            if a is not None:
                s["input_tokens"] += a.input_tokens
                s["output_tokens"] += a.output_tokens
                s["latency_s"] += a.latency_s
    out = {}
    for lang, s in by_lang.items():
        n = s["n"] or 1
        out[lang] = {
            "n": int(s["n"]),
            "pass_rate": s["passed"] / n,
            "answer_accuracy": s["answerable_passed"] / (s["answerable"] or 1),
            "partial_rate": s["partial"] / (s["answerable"] or 1),
            "handover_recall": s["handover_ok"] / (s["unanswerable"] or 1),
            "wrongly_handed_over": int(s["wrongly_handed_over"]),
            "wrong_language": int(s["wrong_language"]),
            "citation_precision": (s["citation_precision_sum"] / s["cited"])
            if s["cited"] else None,
            "errors": int(s["errors"]),
            "ungraded": int(s["ungraded"]),
            "input_tokens": int(s["input_tokens"]),
            "output_tokens": int(s["output_tokens"]),
            "mean_latency_s": s["latency_s"] / n,
        }
    return out
