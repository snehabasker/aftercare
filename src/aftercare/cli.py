"""aftercare command line. Every step reads/writes files under data/, eval/, runs/, results/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import LANGS

CORPUS = Path("data/corpus.jsonl")
QUESTIONS = Path("eval/questions.jsonl")
ROUTER_TRAIN = Path("eval/router_train.jsonl")
EMB_CACHE = Path("data/emb")
RESULTS = Path("results")
RUNS = Path("runs")
AGENT_EVAL = Path("eval/agent")


def make_embedder(name: str):
    from .retrieval import E5Embedder, HashEmbedder

    if name == "e5":
        return E5Embedder("intfloat/multilingual-e5-base")
    if name == "titan":
        from .aws import TitanEmbedder

        return TitanEmbedder()
    if name == "hash":
        return HashEmbedder()
    raise SystemExit(f"unknown embedder {name!r} (e5 | titan | hash)")


def _retriever(embedder_name: str | None):
    from .corpus import load_corpus
    from .retrieval import Retriever

    emb = make_embedder(embedder_name) if embedder_name else None
    return Retriever(load_corpus(CORPUS), emb, cache_dir=EMB_CACHE)


def _questions(split: str, limit: int | None = None):
    from .evaluate import load_questions

    qs = load_questions(QUESTIONS, split)
    return qs[:limit] if limit else qs


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path}")


def cmd_build_corpus(a) -> None:
    from .corpus import build_corpus

    counts = build_corpus(Path("data/raw"), CORPUS)
    print("chunks per language:", counts)


def cmd_eval_retrieval(a) -> None:
    from .evaluate import evaluate_retrieval, format_table

    r = _retriever(a.embedder)
    rows = evaluate_retrieval(r, _questions(a.split))
    for m in ("recall@5", "ndcg@10"):
        print(format_table(rows, m), "\n")
    _write(RESULTS / f"retrieval_{a.embedder}_{a.split}.json", rows)


def _router(a):
    from .router import EmbeddingRouter, LLMRouter, load_train

    if a.router == "none":
        return None
    if a.router.startswith(("ollama:", "bedrock:", "anthropic:", "mantle:", "converse:")):
        from .llm import make_llm

        return LLMRouter(make_llm(a.router))
    emb = make_embedder(a.router)
    path = Path("models") / f"router-{emb.name}.json"
    if path.exists():
        return EmbeddingRouter.load(path, emb)
    r = EmbeddingRouter(emb).fit(*load_train(ROUTER_TRAIN))
    r.save(path)
    print(f"trained router -> {path}")
    return r


def cmd_eval_router(a) -> None:
    from .assistant import HANDOVER_INTENTS

    router = _router(a)
    qs = _questions(a.split)
    rows = []
    for lang in LANGS:
        preds = router.predict([q.q[lang] for q in qs])
        acc = sum(p == q.intent for (p, _), q in zip(preds, qs, strict=True)) / len(qs)
        ho = sum((p in HANDOVER_INTENTS) == (not q.answerable)
                 for (p, _), q in zip(preds, qs, strict=True)) / len(qs)
        rows.append({"lang": lang, "intent_accuracy": acc, "answer_vs_handover_accuracy": ho,
                     "n": len(qs)})
        print(f"{lang}: intent {acc:.3f}  answer-vs-handover {ho:.3f}")
    _write(RESULTS / f"router_{a.router.replace(':', '_')}_{a.split}.json", rows)


def cmd_run(a) -> None:
    from .llm import make_llm
    from .runs import run_answers

    llm = make_llm(a.llm, effort=a.effort)
    retriever = _retriever(a.embedder)
    langs = a.langs.split(",") if a.langs else LANGS

    def progress(i, n, ans):
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n} answered", file=sys.stderr, flush=True)

    answers = run_answers(RUNS / a.name, _questions(a.split, a.limit), llm, retriever,
                          router=_router(a), langs=langs, setting=a.setting, method=a.method,
                          k=a.k, fresh=a.fresh, progress=progress)
    errors = sum(1 for x in answers if x.error)
    print(f"{len(answers)} answers in {RUNS / a.name} ({errors} errors)")


def cmd_agent_eval(a) -> None:
    from .agent import format_agent_summary, load_scenarios, run_agent_eval, summarize_agent
    from .llm import make_llm
    from .policy import load_orders

    llm = make_llm(a.llm, effort=a.effort)
    langs = a.langs.split(",") if a.langs else LANGS
    retriever = _retriever(None) if a.policy_search else None

    def progress(i, n, run):
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n} conversations", file=sys.stderr, flush=True)

    scores = run_agent_eval(RUNS / "agent" / a.name, load_scenarios(AGENT_EVAL / "scenarios.jsonl",
                                                                    a.split),
                            load_orders(AGENT_EVAL / "orders.json"), llm, retriever,
                            langs=langs, progress=progress)
    summary = summarize_agent(scores)
    print(format_agent_summary(summary))
    out = RUNS / "agent" / a.name / f"summary-{a.split}.json"
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {out}")


def cmd_agent(a) -> None:
    """One conversation turn with the resolution agent, printing every tool call."""
    from .agent import Tools, run_agent
    from .judge import detect_lang
    from .llm import make_llm
    from .policy import load_orders

    lang = a.lang or detect_lang(a.message) or "en"
    run = run_agent("cli", a.message, lang, make_llm(a.llm, effort=a.effort),
                    Tools(load_orders(AGENT_EVAL / "orders.json"), None, lang))
    for i, s in enumerate(run.steps, 1):
        print(f"{i}. {json.dumps(s['call'], ensure_ascii=False)}\n   -> "
              f"{json.dumps(s['result'], ensure_ascii=False)[:300]}")
    print(f"\nproposed: {run.final_action}   blocked: {run.rejected or '-'}   "
          f"invented ids: {run.invented_ids or '-'}   status: {run.status}")
    print(f"\n{run.reply}")


def cmd_grade(a) -> None:
    from .assistant import Answer
    from .llm import make_llm
    from .runs import (
        _read_jsonl,
        run_answers,  # noqa: F401  (keeps import graph obvious)
        run_grades,
        summarize,
    )

    judge = None if a.judge == "rules" else make_llm(a.judge, effort=a.effort)
    qs = _questions("all")

    def progress(i, n, g):
        if i % 20 == 0 or i == n:
            print(f"  {i}/{n} graded", file=sys.stderr, flush=True)

    run_dir = RUNS / a.name
    grades = run_grades(run_dir, qs, judge, fresh=a.fresh, progress=progress)
    answers = [Answer(**r) for r in _read_jsonl(run_dir / "answers.jsonl")]
    summary = summarize(qs, answers, grades)
    print_summary(summary)
    tag = (judge.name if judge else "rules").replace("/", "_").replace(":", "_")
    _write(run_dir / f"summary-{tag}.json",
           summary)


def print_summary(summary: dict) -> None:
    keys = [k for k in (*LANGS, "all") if k in summary]
    print("| metric | " + " | ".join(keys) + " |")
    print("|---|" + "---|" * len(keys))
    for m in ("answer_accuracy", "partial_rate", "handover_recall", "citation_precision",
              "wrongly_handed_over", "wrong_language", "errors", "ungraded"):
        cells = []
        for k in keys:
            v = summary[k][m]
            cells.append("–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        print(f"| {m} | " + " | ".join(cells) + " |")


def cmd_label(a) -> None:
    from .labels import label_interactive

    label_interactive(RUNS / a.name, _questions("all"), Path(a.out), langs=a.langs.split(","),
                      limit=a.limit, seed=a.seed)


def cmd_calibrate(a) -> None:
    from .calibrate import calibration_report

    report = calibration_report(Path(a.labels), [Path(p) for p in a.grades])
    print(json.dumps(report, indent=2))
    _write(RESULTS / f"calibration_{Path(a.labels).stem}.json", report)


def cmd_train_router(a) -> None:
    from .router import EmbeddingRouter, load_train

    emb = make_embedder(a.embedder)
    r = EmbeddingRouter(emb).fit(*load_train(ROUTER_TRAIN))
    path = Path("models") / f"router-{emb.name}.json"
    r.save(path)
    print(f"trained on {ROUTER_TRAIN} (English only) -> {path}")


def cmd_package(a) -> None:
    from .package import package_lambda, package_router

    if a.what == "router":
        print("wrote", package_router(Path(a.router_json), Path("build/router.tar.gz")))
    else:
        print("wrote", package_lambda(CORPUS, EMB_CACHE, a.embedder_name,
                                      Path("build/lambda.zip")))


def cmd_invariance(a) -> None:
    from .invariance import invariance_report, run_invariance
    from .llm import make_llm

    def progress(i, n):
        if i % 20 == 0 or i == n:
            print(f"  {i}/{n} judged", file=sys.stderr, flush=True)

    jpath = run_invariance(RUNS / a.name, _questions("all"), Path(a.labels),
                           make_llm(a.translator, effort=a.effort),
                           make_llm(a.judge, effort=a.effort), progress=progress)
    report = invariance_report(jpath)
    print(json.dumps(report, indent=2))
    _write(RESULTS / f"invariance_{a.name}_{jpath.stem}.json", report)


def cmd_ask(a) -> None:
    from .aws import call_function_url

    payload = {"question": a.question}
    if a.lang:
        payload["lang"] = a.lang
    if a.session:
        payload["session_id"] = a.session
    print(json.dumps(call_function_url(a.url, payload), indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="aftercare")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build-corpus", help="fetch EU directives (5 languages) and chunk them")

    s = sub.add_parser("eval-retrieval", help="BM25 / dense / hybrid, mono vs cross-lingual")
    s.add_argument("--embedder", default="e5")
    s.add_argument("--split", default="dev", choices=["dev", "test", "all"])

    s = sub.add_parser("eval-router", help="intent routing accuracy per language")
    s.add_argument("--router", default="e5", help="e5 | titan | ollama:<model> | bedrock:<model>")
    s.add_argument("--split", default="all", choices=["dev", "test", "all"])

    s = sub.add_parser("run", help="answer the benchmark with one assistant configuration")
    s.add_argument("--name", required=True)
    s.add_argument("--llm", required=True, help="ollama:<model> | bedrock:<model>")
    s.add_argument("--effort", default="low")
    s.add_argument("--embedder", default="e5")
    s.add_argument("--router", default="e5")
    s.add_argument("--split", default="test", choices=["dev", "test", "all"])
    s.add_argument("--setting", default="mono", choices=["mono", "cross"])
    s.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--langs", default="")
    s.add_argument("--limit", type=int)
    s.add_argument("--fresh", action="store_true")

    s = sub.add_parser("grade", help="rules + LLM judge over a run's answers")
    s.add_argument("--name", required=True)
    s.add_argument("--judge", default="rules", help="rules | ollama:<model> | bedrock:<model>")
    s.add_argument("--effort", default="low")
    s.add_argument("--fresh", action="store_true")

    s = sub.add_parser("label", help="human-label a sample of a run's answers (terminal)")
    s.add_argument("--name", required=True)
    s.add_argument("--out", default="eval/human_labels.jsonl")
    s.add_argument("--langs", default="en,fr")
    s.add_argument("--limit", type=int, default=60)
    s.add_argument("--seed", type=int, default=13)

    s = sub.add_parser("calibrate", help="judge-vs-human agreement per language")
    s.add_argument("--labels", default="eval/human_labels.jsonl")
    s.add_argument("--grades", nargs="+", required=True)

    s = sub.add_parser("train-router", help="fit the intent router on English examples")
    s.add_argument("--embedder", default="e5", help="e5 | titan")

    s = sub.add_parser("package", help="build deploy artifacts into build/")
    s.add_argument("what", choices=["router", "lambda"])
    s.add_argument("--router-json", default="models/router-multilingual-e5-base.json")
    s.add_argument("--embedder-name", default="multilingual-e5-base")

    s = sub.add_parser("invariance",
                       help="judge the same labelled answers translated into 4 languages")
    s.add_argument("--name", required=True)
    s.add_argument("--labels", default="eval/human_labels.jsonl")
    s.add_argument("--translator", required=True)
    s.add_argument("--judge", required=True)
    s.add_argument("--effort", default="low")

    s = sub.add_parser("agent-eval", help="resolution agent on eval/agent/scenarios.jsonl")
    s.add_argument("--name", required=True)
    s.add_argument("--llm", required=True)
    s.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    s.add_argument("--langs")
    s.add_argument("--effort", default="low")
    s.add_argument("--policy-search", action="store_true", help="enable the search_policy tool")

    s = sub.add_parser("agent", help="one turn with the resolution agent (shows tool calls)")
    s.add_argument("message")
    s.add_argument("--llm", required=True)
    s.add_argument("--lang")
    s.add_argument("--effort", default="low")

    s = sub.add_parser("ask", help="ask the deployed assistant (SigV4-signed function URL call)")
    s.add_argument("question")
    s.add_argument("--url", required=True, help="terraform -chdir=deploy/aws output function_url")
    s.add_argument("--lang")
    s.add_argument("--session")

    a = p.parse_args(argv)
    {"build-corpus": cmd_build_corpus, "eval-retrieval": cmd_eval_retrieval,
     "eval-router": cmd_eval_router, "run": cmd_run, "grade": cmd_grade, "label": cmd_label,
     "calibrate": cmd_calibrate, "train-router": cmd_train_router,
     "package": cmd_package, "ask": cmd_ask,
     "invariance": cmd_invariance, "agent-eval": cmd_agent_eval, "agent": cmd_agent}[a.cmd](a)


if __name__ == "__main__":
    main()
