from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from aftercare.corpus import (
    LANGS,
    Chunk,
    align_languages,
    build_corpus,
    load_corpus,
    parse_directive,
)

REPO = Path(__file__).resolve().parents[1]


def xhtml(articles: str) -> str:
    return f"<html><body>{articles}</body></html>"


ART = """
<div class="eli-subdivision" id="art_10">
  <p class="oj-ti-art">Article 10</p>
  <div class="eli-title"><p class="oj-sti-art">Liability of the seller</p></div>
  <p class="oj-normal">1.   The seller shall be liable for two years.</p>
  <p class="oj-normal">2.   Member States may:</p>
  <table><tr><td><p class="oj-normal">(a)</p></td><td><p class="oj-normal">extend it;</p></td></tr>
         <tr><td><p class="oj-normal">(b)</p></td><td><p class="oj-normal">shorten it for used goods.</p></td></tr></table>
  <p class="oj-note">a footnote that must not leak</p>
</div>
<div class="eli-subdivision" id="art_11">
  <p class="oj-ti-art">Article 11</p>
  <div class="eli-title"><p class="oj-sti-art">Burden of proof</p></div>
  <p class="oj-normal">A lack of conformity within one year is presumed.</p>
</div>
<div class="eli-subdivision" id="art_12">
  <p class="oj-ti-art">Article 12</p>
  <p class="oj-normal">(1)   In the Annex, point 3 is replaced.</p>
  <p class="oj-normal">(2)   In Annex I, point 7 is replaced.</p>
</div>
"""


def test_parse_paragraphs_points_and_unnumbered_articles():
    chunks = parse_directive(xhtml(ART), "SGD", "en")
    by_id = {c.id: c for c in chunks}
    assert list(by_id) == ["SGD:10(1)", "SGD:10(2)", "SGD:11", "SGD:12(1)", "SGD:12(2)"]
    assert by_id["SGD:10(1)"].text == "The seller shall be liable for two years."
    # lettered points from table rows fold into their paragraph
    assert by_id["SGD:10(2)"].text == "Member States may: (a) extend it; (b) shorten it for used goods."
    assert "footnote" not in " ".join(c.text for c in chunks)
    assert by_id["SGD:11"].paragraph is None
    assert by_id["SGD:10(1)"].title == "Article 10 — Liability of the seller"


def test_duplicate_paragraph_numbers_fail_loudly():
    art = ART.replace("2.   Member States", "1.   Member States")
    with pytest.raises(ValueError, match="duplicate chunk ids"):
        parse_directive(xhtml(art), "SGD", "en")


def _c(cid, lang, art, para, text="t"):
    return Chunk(cid, lang, "CRD", art, para, f"Article {art}", text)


def test_align_merges_articles_split_differently_across_languages():
    by_lang = {lang: [_c("CRD:2", lang, "2", None, "defs"), _c("CRD:9(1)", lang, "9", 1)]
               for lang in LANGS}
    # Spanish numbers the definitions, English does not
    by_lang["es"] = [_c("CRD:2(1)", "es", "2", 1, "uno"), _c("CRD:2(2)", "es", "2", 2, "dos"),
                     _c("CRD:9(1)", "es", "9", 1)]
    aligned = align_languages(by_lang)
    for lang in LANGS:
        assert [c.id for c in aligned[lang]] == ["CRD:2", "CRD:9(1)"]
    assert aligned["es"][0].text == "1. uno 2. dos"


def test_build_corpus_fetches_every_language_and_checks_parallel_ids(tmp_path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Accept-Language"])
        return httpx.Response(200, text=xhtml(ART))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    counts = build_corpus(tmp_path / "raw", tmp_path / "corpus.jsonl", client=client)
    assert counts == {lang: 15 for lang in LANGS}  # 3 directives x 5 chunks
    assert sorted(set(seen)) == ["deu", "eng", "fra", "ita", "spa"]
    # second build reads the cache: no new requests
    n = len(seen)
    build_corpus(tmp_path / "raw", tmp_path / "corpus.jsonl", client=client)
    assert len(seen) == n
    assert len(load_corpus(tmp_path / "corpus.jsonl")) == 75


def test_committed_corpus_is_parallel():
    chunks = load_corpus(REPO / "data" / "corpus.jsonl")
    ids = {lang: [c.id for c in chunks if c.lang == lang] for lang in LANGS}
    assert len(ids["en"]) == 215
    assert all(ids[lang] == ids["en"] for lang in LANGS)
    assert all(c.text.strip() for c in chunks)


def test_committed_questions_reference_real_chunks():
    ids = {c.id for c in load_corpus(REPO / "data" / "corpus.jsonl")}
    rows = [json.loads(x) for x in (REPO / "eval" / "questions.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 71
    for r in rows:
        assert set(r["q"]) == set(LANGS), r["id"]
        assert all(r["q"][lg].strip() for lg in LANGS)
        assert r["answerable"] == bool(r["gold"]) == bool(r["facts"])
        assert set(r["gold"]) <= ids, r["id"]
    # every intent has dev and test questions
    intents = {r["intent"] for r in rows}
    for intent in intents:
        assert {r["split"] for r in rows if r["intent"] == intent} == {"dev", "test"}
