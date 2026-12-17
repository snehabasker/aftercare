from __future__ import annotations

import numpy as np
import pytest

from aftercare.evaluate import evaluate_retrieval
from aftercare.retrieval import BM25, HashEmbedder, Retriever, mrr_at, ndcg_at, recall_at, tokenize

from .conftest import make_q


def test_tokenize_stems_and_folds_accents():
    assert tokenize("Garantías", "es") == tokenize("garantías", "es")
    assert tokenize("résiliation", "fr")[0].isascii()  # accents folded after stemming
    assert tokenize("Lieferungen", "de") == tokenize("Lieferung", "de")
    assert tokenize("a b", "en") == []  # single-character tokens are dropped
    # long numbers (order ids, amounts) are dropped; short ones (14 days) kept
    assert "14" in tokenize("14 days", "en")
    assert "123456" not in tokenize("order 123456", "en")


def test_bm25_ranks_matching_doc_first():
    docs = [tokenize(t, "en") for t in ["two years seller liable", "withdraw within 14 days",
                                         "repairer of their choice"]]
    s = BM25(docs).scores(tokenize("how many days to withdraw", "en"))
    assert int(np.argmax(s)) == 1
    assert BM25(docs).scores(tokenize("zzzz", "en")).sum() == 0


def test_metrics():
    assert recall_at(["a", "b", "c"], ["c", "d"], 3) == 0.5
    assert mrr_at(["x", "a"], ["a"]) == 0.5
    assert mrr_at(["x"], ["a"]) == 0.0
    assert ndcg_at(["a"], ["a"]) == pytest.approx(1.0)
    assert 0 < ndcg_at(["x", "a"], ["a"]) < 1


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_monolingual_search_finds_gold(retriever, method):
    hits = retriever.search("vendeur responsable deux ans livraison", "fr", method=method, k=3)
    assert hits[0].id == "SGD:10(1)"


def test_cross_lingual_searches_english_corpus(retriever):
    hits = retriever.search("14 Tagen widerrufen", "de", corpus_lang="en", method="dense", k=3)
    assert {h.id for h in hits} <= {"SGD:10(1)", "CRD:9(1)", "R2R:5(8)"}
    assert retriever.chunk(hits[0].id, "en").lang == "en"


def test_dense_without_embedder_is_an_error(chunks):
    r = Retriever(chunks)
    with pytest.raises(ValueError, match="needs an embedder"):
        r.search("x", "en", method="dense")


def test_passage_vectors_are_cached(tmp_path, chunks):
    calls = []

    class Counting(HashEmbedder):
        def embed(self, texts, kind):
            calls.append(kind)
            return super().embed(texts, kind)

    Retriever(chunks, Counting(), cache_dir=tmp_path)
    n = len(calls)
    Retriever(chunks, Counting(), cache_dir=tmp_path)
    assert len(calls) == n  # second build read every language from cache
    assert len(list(tmp_path.glob("*.npy"))) == 5


def test_evaluate_retrieval_rows(retriever, q_answerable, q_unanswerable):
    rows = evaluate_retrieval(retriever, [q_answerable, q_unanswerable], methods=["bm25"])
    assert {r["setting"] for r in rows} == {"mono", "cross"}
    assert not any(r["setting"] == "cross" and r["lang"] == "en" for r in rows)
    assert all(r["n"] == 1 for r in rows)  # unanswerable questions are not scored
    mono_en = next(r for r in rows if r["setting"] == "mono" and r["lang"] == "en")
    assert mono_en["recall@5"] == 1.0
    assert make_q().answerable
