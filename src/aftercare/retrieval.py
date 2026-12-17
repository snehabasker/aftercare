"""Retrieval over the parallel corpus: BM25 (per-language Snowball stems), dense, and hybrid RRF.

Two settings matter for a multilingual assistant:

* **monolingual** - the question is searched in the corpus of its own language;
* **cross-lingual** - every question is searched in the English corpus only (what you get when
  the knowledge base exists in one language).

Because chunk ids are parallel, the same gold ids score both settings.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import snowballstemmer

from .corpus import Chunk

_STEMMER_NAME = {"en": "english", "fr": "french", "de": "german", "es": "spanish", "it": "italian"}
_WORD = re.compile(r"\w+", re.UNICODE)


def _fold(text: str) -> str:
    # lower-case and strip accents after stemming input is normalised: "garantía" -> "garantia"
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokenize(text: str, lang: str) -> list[str]:
    stemmer = snowballstemmer.stemmer(_STEMMER_NAME[lang])
    words = [w for w in _WORD.findall(text.lower()) if not w.isdigit() or len(w) <= 4]
    return [_fold(s) for s in stemmer.stemWords(words) if len(s) > 1]


class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / (self.avg or 1.0))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=float)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        """Return L2-normalised vectors; ``kind`` is "query" or "passage"."""
        ...


class E5Embedder:
    """intfloat/multilingual-e5-* via sentence-transformers (needs the ``dense`` extra)."""

    def __init__(self, model: str = "intfloat/multilingual-e5-base", device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model.split("/")[-1]
        self._m = SentenceTransformer(model, device=device)

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        prefix = "query: " if kind == "query" else "passage: "
        return self._m.encode(
            [prefix + t for t in texts], normalize_embeddings=True, batch_size=32,
            show_progress_bar=False,
        )


class HashEmbedder:
    """Deterministic bag-of-character-trigrams embedder for tests (no model download)."""

    name = "hash"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            t = _fold(t)
            for j in range(len(t) - 2):
                h = int(hashlib.md5(t[j : j + 3].encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def passage_text(c: Chunk) -> str:
    return f"{c.title}. {c.text}"


@dataclass
class Hit:
    id: str
    score: float


class Retriever:
    """Per-language BM25 and dense indexes over the corpus.

    ``method``: "bm25", "dense" or "hybrid" (reciprocal-rank fusion of the two, k=60).
    """

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None,
                 cache_dir: Path | None = None, rrf_k: int = 60):
        self.rrf_k = rrf_k
        self.embedder = embedder
        self.by_lang: dict[str, list[Chunk]] = {}
        for c in chunks:
            self.by_lang.setdefault(c.lang, []).append(c)
        self.bm25 = {
            lang: BM25([tokenize(passage_text(c), lang) for c in cs])
            for lang, cs in self.by_lang.items()
        }
        self.vecs: dict[str, np.ndarray] = {}
        if embedder is not None:
            for lang, cs in self.by_lang.items():
                self.vecs[lang] = self._passage_vectors(lang, cs, cache_dir)

    def _passage_vectors(self, lang: str, cs: list[Chunk], cache_dir: Path | None) -> np.ndarray:
        assert self.embedder is not None
        texts = [passage_text(c) for c in cs]
        if cache_dir is None:
            return self.embedder.embed(texts, "passage")
        digest = hashlib.sha1("\n".join(texts).encode()).hexdigest()[:12]
        path = cache_dir / f"{self.embedder.name}_{lang}_{digest}.npy"
        if path.exists():
            return np.load(path)
        vecs = np.asarray(self.embedder.embed(texts, "passage"), dtype=np.float32)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        return vecs

    def _rank(self, scores: np.ndarray) -> list[int]:
        return list(np.argsort(-scores, kind="stable"))

    def search(self, query: str, query_lang: str, corpus_lang: str | None = None,
               method: str = "hybrid", k: int = 10,
               query_vec: np.ndarray | None = None) -> list[Hit]:
        corpus_lang = corpus_lang or query_lang
        cs = self.by_lang[corpus_lang]
        if method in ("dense", "hybrid") and self.embedder is None:
            raise ValueError(f"method {method!r} needs an embedder")
        if method == "bm25":
            # the query is stemmed with the *corpus* language's stemmer: in the cross-lingual
            # setting that is what a monolingual index would do with a foreign query
            s = self.bm25[corpus_lang].scores(tokenize(query, corpus_lang))
            order = self._rank(s)
            return [Hit(cs[i].id, float(s[i])) for i in order[:k]]
        if query_vec is None:
            query_vec = self.embedder.embed([query], "query")[0]
        d = self.vecs[corpus_lang] @ query_vec
        if method == "dense":
            order = self._rank(d)
            return [Hit(cs[i].id, float(d[i])) for i in order[:k]]
        if method != "hybrid":
            raise ValueError(f"unknown method {method!r}")
        b = self.bm25[corpus_lang].scores(tokenize(query, corpus_lang))
        fused = np.zeros(len(cs))
        for scores in (b, d):
            for rank, i in enumerate(self._rank(scores)):
                fused[i] += 1.0 / (self.rrf_k + rank + 1)
        order = self._rank(fused)
        return [Hit(cs[i].id, float(fused[i])) for i in order[:k]]

    def chunk(self, cid: str, lang: str) -> Chunk:
        for c in self.by_lang[lang]:
            if c.id == cid:
                return c
        raise KeyError(f"{lang}:{cid}")


# ---------------------------------------------------------------- metrics


def recall_at(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    return len(set(ranked[:k]) & set(gold)) / len(set(gold))


def mrr_at(ranked: Sequence[str], gold: Sequence[str], k: int = 10) -> float:
    for i, cid in enumerate(ranked[:k]):
        if cid in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked: Sequence[str], gold: Sequence[str], k: int = 10) -> float:
    g = set(gold)
    dcg = sum(1 / math.log2(i + 2) for i, cid in enumerate(ranked[:k]) if cid in g)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / ideal if ideal else 0.0
