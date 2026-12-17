"""EU consumer-law corpus: official texts in five languages, chunked per article paragraph.

Every language version of a directive has the same structure (``art_10`` is Article 10 in all
of them), so a chunk id like ``SGD:10(1)`` names the same legal provision in every language.
That parallel structure is what lets one gold answer serve five languages.

Source: the EU Publications Office (Cellar), which serves the Official Journal XHTML.
EUR-Lex content may be reused with acknowledgement (Commission Decision 2011/833/EU).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

LANGS = ("en", "fr", "de", "es", "it")
CELLAR_LANG = {"en": "eng", "fr": "fra", "de": "deu", "es": "spa", "it": "ita"}

# short code -> (CELEX number, English name)
DIRECTIVES = {
    "SGD": ("32019L0771", "Sale of Goods Directive (EU) 2019/771"),
    "CRD": ("32011L0083", "Consumer Rights Directive 2011/83/EU"),
    "R2R": ("32024L1799", "Right to Repair Directive (EU) 2024/1799"),
}

CELLAR_URL = "http://publications.europa.eu/resource/celex/{celex}"

_ART_ID = re.compile(r"^art_(\d+[a-z]?)$")
_PARA_START = re.compile(r"^\(?(\d+)[.)]\s")
_POINT_LABEL = re.compile(r"^\(?([a-z]{1,4}|\d{1,2}|[ivx]{1,5})\)$")


@dataclass(frozen=True)
class Chunk:
    id: str  # parallel id, same in every language, e.g. "SGD:10(1)"
    lang: str
    doc: str
    article: str
    paragraph: int | None
    title: str  # "Article 10 — Liability of the seller" in the chunk's language
    text: str

    @property
    def key(self) -> str:
        return f"{self.lang}:{self.id}"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def parse_directive(xhtml: bytes | str, doc: str, lang: str) -> list[Chunk]:
    """Split one Official Journal XHTML into paragraph chunks.

    Paragraphs are recognised by their leading number ("1.   The seller ..."), which the OJ uses
    in every language. Lettered points that the OJ lays out as two-cell table rows are folded into
    the paragraph they belong to as "(a) text". An article without numbered paragraphs is a
    single chunk with ``paragraph=None``.
    """
    if isinstance(xhtml, str):
        xhtml = xhtml.encode("utf-8")
    from lxml import html as lxml_html  # build time only: the Lambda bundle has no lxml

    tree = lxml_html.fromstring(xhtml)
    chunks: list[Chunk] = []
    for art in tree.xpath('//div[@class="eli-subdivision"][starts-with(@id, "art_")]'):
        m = _ART_ID.match(art.get("id", ""))
        if not m:
            continue
        number = m.group(1)
        heading = _clean(" ".join(art.xpath('./p[@class="oj-ti-art"]//text()')))
        subtitle = _clean(" ".join(art.xpath('.//p[@class="oj-sti-art"]//text()')))
        title = f"{heading} — {subtitle}" if subtitle else heading

        paragraphs: list[tuple[int | None, list[str]]] = [(None, [])]
        pending_label = ""
        for p in art.xpath(".//p"):
            cls = p.get("class", "")
            if cls in ("oj-ti-art", "oj-sti-art") or "oj-note" in cls:
                continue
            text = _clean(p.text_content())
            if not text:
                continue
            in_cell = any(a.tag == "td" for a in p.iterancestors())
            if in_cell and _POINT_LABEL.match(text):
                pending_label = text if text.startswith("(") else f"({text}"
                continue
            if pending_label:
                text = f"{pending_label} {text}"
                pending_label = ""
            para = _PARA_START.match(text) if not in_cell else None
            if para:
                paragraphs.append((int(para.group(1)), [text[para.end():].strip()]))
            else:
                paragraphs[-1][1].append(text)

        intro_num, intro = paragraphs[0]
        numbered = paragraphs[1:]
        if numbered and intro:  # text before "1." (rare) goes with paragraph 1
            numbered[0] = (numbered[0][0], intro + numbered[0][1])
        if not numbered:
            numbered = [(None, intro)]
        for num, parts in numbered:
            body = " ".join(parts).strip()
            if not body:
                continue
            cid = f"{doc}:{number}" + (f"({num})" if num is not None else "")
            chunks.append(Chunk(cid, lang, doc, number, num, title, body))
    _dedupe_ids(chunks)
    return chunks


def _dedupe_ids(chunks: list[Chunk]) -> None:
    seen = {c.id for c in chunks}
    if len(seen) != len(chunks):
        dupes = sorted({c.id for c in chunks if sum(d.id == c.id for d in chunks) > 1})
        raise ValueError(f"duplicate chunk ids (paragraph numbering broke): {dupes[:5]}")


def fetch(doc: str, lang: str, raw_dir: Path, client=None) -> bytes:
    """Download (or read the cached copy of) one directive in one language."""
    import httpx

    path = raw_dir / f"{doc}_{lang}.xhtml"
    if path.exists():
        return path.read_bytes()
    celex = DIRECTIVES[doc][0]
    own = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    try:
        r = client.get(
            CELLAR_URL.format(celex=celex),
            headers={"Accept": "application/xhtml+xml", "Accept-Language": CELLAR_LANG[lang]},
        )
        r.raise_for_status()
    finally:
        if own:
            client.close()
    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return r.content


def align_languages(by_lang: dict[str, list[Chunk]]) -> dict[str, list[Chunk]]:
    """Keep paragraph chunks only for articles split the same way in every language.

    The official translations do not always number paragraphs the same way (Spanish numbers
    the Consumer Rights Directive definitions "1)" where English puts them in a table), so an
    article whose paragraph ids differ between languages is merged into one article-level
    chunk in *all* languages. Merging, rather than guessing, keeps every id parallel.
    """
    def split(chunks: list[Chunk]) -> dict[tuple[str, str], list[Chunk]]:
        out: dict[tuple[str, str], list[Chunk]] = {}
        for c in chunks:
            out.setdefault((c.doc, c.article), []).append(c)
        return out

    per_lang = {lang: split(chunks) for lang, chunks in by_lang.items()}
    articles = set().union(*(s.keys() for s in per_lang.values()))
    disagree = {
        a for a in articles
        if len({tuple(c.id for c in s.get(a, [])) for s in per_lang.values()}) > 1
    }
    aligned: dict[str, list[Chunk]] = {}
    for lang, chunks in by_lang.items():
        out: list[Chunk] = []
        done: set[tuple[str, str]] = set()
        for c in chunks:
            a = (c.doc, c.article)
            if a not in disagree:
                out.append(c)
            elif a not in done:
                parts = per_lang[lang][a]
                text = " ".join(
                    (f"{p.paragraph}. " if p.paragraph is not None else "") + p.text for p in parts
                )
                cid = f"{c.doc}:{c.article}"
                out.append(Chunk(cid, lang, c.doc, c.article, None, c.title, text))
                done.add(a)
        aligned[lang] = out
    return aligned


def build_corpus(raw_dir: Path, out: Path, client=None) -> dict[str, int]:
    """Fetch and parse all directives in all languages; write JSONL; return per-language counts.

    Fails if a language version does not have exactly the same chunk ids as English: the
    benchmark depends on parallel ids.
    """
    by_lang: dict[str, list[Chunk]] = {}
    for lang in LANGS:
        by_lang[lang] = []
        for doc in DIRECTIVES:
            by_lang[lang] += parse_directive(fetch(doc, lang, raw_dir, client), doc, lang)
    by_lang = align_languages(by_lang)
    ref = [c.id for c in by_lang["en"]]
    for lang, chunks in by_lang.items():
        ids = [c.id for c in chunks]
        if ids != ref:
            missing = sorted(set(ref) - set(ids))[:5]
            extra = sorted(set(ids) - set(ref))[:5]
            raise ValueError(f"{lang} is not parallel to en: missing {missing}, extra {extra}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for lang in LANGS:
            for c in by_lang[lang]:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return {lang: len(chunks) for lang, chunks in by_lang.items()}


def load_corpus(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
