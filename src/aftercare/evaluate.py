"""Benchmark loading and retrieval evaluation."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import LANGS
from .retrieval import Retriever, mrr_at, ndcg_at, recall_at


@dataclass(frozen=True)
class Question:
    id: str
    intent: str
    answerable: bool
    gold: tuple[str, ...]
    facts: tuple[str, ...]
    split: str
    q: dict[str, str]


def load_questions(path: Path, split: str | None = None) -> list[Question]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if split and split != "all" and r["split"] != split:
                continue
            out.append(Question(r["id"], r["intent"], r["answerable"], tuple(r["gold"]),
                                tuple(r["facts"]), r["split"], r["q"]))
    return out


def evaluate_retrieval(retriever: Retriever, questions: Iterable[Question],
                       methods: Iterable[str] = ("bm25", "dense", "hybrid"),
                       settings: Iterable[str] = ("mono", "cross"),
                       langs: Iterable[str] = LANGS) -> list[dict]:
    """One row per (method, setting, language): recall@1/5, MRR@10, nDCG@10 on answerable questions.

    ``mono``: query searched in its own language's corpus; ``cross``: in the English corpus.
    """
    qs = [q for q in questions if q.answerable]
    langs = list(langs)
    methods = list(methods)
    # embed every query once and reuse it across methods/settings
    qvec: dict[tuple[str, str], np.ndarray] = {}
    if retriever.embedder is not None and any(m != "bm25" for m in methods):
        for lang in langs:
            vecs = retriever.embedder.embed([q.q[lang] for q in qs], "query")
            for q, v in zip(qs, vecs, strict=True):
                qvec[(q.id, lang)] = v
    rows = []
    for method in methods:
        for setting in settings:
            for lang in langs:
                corpus_lang = lang if setting == "mono" else "en"
                if setting == "cross" and lang == "en":
                    continue  # identical to mono
                r1 = r5 = mrr = ndcg = 0.0
                for q in qs:
                    hits = retriever.search(q.q[lang], lang, corpus_lang, method, k=10,
                                            query_vec=qvec.get((q.id, lang)))
                    ranked = [h.id for h in hits]
                    r1 += recall_at(ranked, q.gold, 1)
                    r5 += recall_at(ranked, q.gold, 5)
                    mrr += mrr_at(ranked, q.gold)
                    ndcg += ndcg_at(ranked, q.gold)
                n = len(qs) or 1
                rows.append({"method": method, "setting": setting, "lang": lang, "n": len(qs),
                             "recall@1": r1 / n, "recall@5": r5 / n, "mrr@10": mrr / n,
                             "ndcg@10": ndcg / n})
    return rows


def format_table(rows: list[dict], metric: str) -> str:
    """Pivot rows into method/setting x language for one metric (markdown)."""
    langs = [lg for lg in LANGS if any(r["lang"] == lg for r in rows)]
    keys = []
    for r in rows:
        k = (r["method"], r["setting"])
        if k not in keys:
            keys.append(k)
    lines = [f"| {metric} | " + " | ".join(langs) + " | mean |",
             "|---|" + "---|" * (len(langs) + 1)]
    for method, setting in keys:
        vals = {r["lang"]: r[metric] for r in rows
                if (r["method"], r["setting"]) == (method, setting)}
        cells = [f"{vals[lg]:.3f}" if lg in vals else "–" for lg in langs]
        mean = sum(vals.values()) / len(vals)
        lines.append(f"| {method} / {setting} | " + " | ".join(cells) + f" | {mean:.3f} |")
    return "\n".join(lines)
