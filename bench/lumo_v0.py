"""
Lumo Admission Gate: decide which retrieved sentences a language model is allowed to read.

Two deterministic steps over retrieved passages (no model call, standard library only):

1. Query-focused extractive compression. Each passage is split into sentences; the sentences relevant to the
   question are kept, ranked by BM25 over all retrieved sentences, within a character budget and at most
   PER_PASSAGE_MAX_SENTENCES per passage. Nothing is paraphrased, so quotations and citations stay exact.

2. Admission. Every kept sentence gets an integer admission score K: the weight of its source class (official +3,
   internal +2, external +1, unverified 0, outdated -2, false -3), plus the weight of every other independent
   source that states the same fact, minus the weight of every reliable source that states a conflicting value.
   Only K >= 1 is admitted; K = 0 is quarantined and K <= -1 blocked, and both are only counted. Two pages of one
   source count once. K is only as good as the source classes behind it.

A paradox guard (is_self_referential) recognises self-referential prompts ("this statement is false"), which have
no grounding context (K = 0) and need no retrieval at all.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

SOURCE_WEIGHTS: dict[str, int] = {"official": 3, "internal": 2, "external": 1, "unverified": 0, "outdated": -2,
                                  "false": -3}

MIN_SENTENCE_CHARS = 25
CONFLICT_OVERLAP = 0.8
SAME_OVERLAP = 0.7
PER_PASSAGE_MAX_SENTENCES = 6

# Sentence boundary: ., ! or ? followed by space and an upper-case letter, digit or opening bracket. Abbreviations
# ("et al.", "Fig.", "e.g.") and decimals are not boundaries.
_ABBREV = r"(?<!\bet al\.)(?<!\bFig\.)(?<!\bEq\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bapprox\.)(?<!\bRef\.)(?<!\bNo\.)"
_SENT_SPLIT = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z0-9(\[$\\])")
_WORD = re.compile(r"[a-z][a-z0-9]+|\d+(?:\.\d+)?")
_STOP = frozenset(
    "the a an and or of to in on for with by from at as is are was were be been being this that these those it its "
    "their there which who whom what when where why how than then also into over under between about such can may "
    "might will would should could does do did has have had not no but if so we our you your they them he she his "
    "her one two using used use based study paper results show shows shown".split()
)

# Host tables for the default URL classifier. Pass your own classifier to gate() for your sources.
FORUM_HOSTS = ("reddit.com", "quora.com", "stackexchange.com", "stackoverflow.com", "twitter.com", "x.com",
               "facebook.com", "medium.com", "tiktok.com", "youtube.com", "answers.com")
OFFICIAL_HOSTS = ("nist.gov", "iso.org", "iec.ch", "bipm.org", "astm.org", "ansi.org", "ietf.org", "w3.org",
                  "cen.eu", "europa.eu", "who.int", "nasa.gov", "noaa.gov", "epa.gov", "fda.gov", "nrc.gov", "faa.gov")
INTERNAL_HOSTS = ("doi.org", "nature.com", "science.org", "sciencedirect.com", "springer.com", "link.springer.com",
                  "wiley.com", "onlinelibrary.wiley.com", "acs.org", "aps.org", "iop.org", "ieeexplore.ieee.org",
                  "aip.org", "tandfonline.com", "cambridge.org", "oup.com", "zbmath.org", "ams.org", "siam.org",
                  "zenodo.org")
_LEVELS = {
    "official": ("report", "standard", "technical report", "regulation"),
    "internal": ("journal", "conference", "peer-reviewed", "textbook", "reference", "book"),
    "external": ("preprint",),
}


def tokens(text: str) -> list[str]:
    """Lower-cased content words and numbers, stop words removed."""
    return [w for w in _WORD.findall((text or "").lower()) if w not in _STOP]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


# ------------------------------------------------------------------------------------------------- source classes
def _host(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _on(host: str, hosts: tuple[str, ...]) -> bool:
    return any(host == h or host.endswith("." + h) for h in hosts)


def url_class(url: str) -> str:
    """Source class of a web page from its host: forums and social media are unverified; standards bodies and
    regulators official; journals, publishers, repositories and universities internal; anything else external."""
    host = _host(url)
    if not host:
        return "external"
    if _on(host, FORUM_HOSTS):
        return "unverified"
    if _on(host, OFFICIAL_HOSTS) or host.endswith(".gov"):
        return "official"
    if _on(host, INTERNAL_HOSTS) or host.endswith(".edu") or ".ac." in host:
        return "internal"
    return "external"


def passage_class(p: dict[str, Any]) -> str:
    """Source class of a passage: an explicit `source_class`, else retracted -> false, else its `evidence_level`
    (report/standard official; journal, conference, textbook, reference internal; preprint external), else its URL."""
    explicit = str(p.get("source_class") or "").lower()
    if explicit in SOURCE_WEIGHTS:
        return explicit
    if p.get("retracted") or str(p.get("integrity_status") or "").lower() in ("retracted", "withdrawn"):
        return "false"
    level = str(p.get("evidence_level") or "").lower()
    for cls in ("external", "official", "internal"):  # "preprint" first: a preprint is not a peer-reviewed journal
        if level and any(word in level for word in _LEVELS[cls]):
            return cls
    return url_class(str(p.get("url") or p.get("link") or ""))


# ------------------------------------------------------------------------------------------------- relation
def _stems(text: str) -> set[str]:
    """Fact signature: 5-letter stems of the words of 4+ letters, numbers removed."""
    text = re.sub(r"\d+(?:[.,]\d+)?", " ", text.lower())
    return {w[:5] for w in re.findall(r"[a-z]+", text) if len(w) >= 4}


def _numbers(text: str) -> list[str]:
    return sorted(x.replace(",", ".") for x in re.findall(r"\d+(?:[.,]\d+)?", text))


def _same_conditions(na: list[str], nb: list[str]) -> bool:
    """Whether two statements with different numbers state one quantity differently (a conflict) rather than the same
    relation under different conditions. One number each: a conflict ("450 MPa" vs "520 MPa"). More: a conflict only
    when some numbers are shared (the conditions) and others differ ("100 C at 1 atm" vs "105 C at 1 atm"); when
    every number differs ("100 C at 1 atm" vs "120 C at 2 atm") the conditions differ, which is no conflict."""
    if len(na) == 1 and len(nb) == 1:
        return True
    return bool(set(na) & set(nb))


def relate(a: str, b: str) -> str:
    """"same" (the same words and numbers), "conflict" (the same statement with another number) or "new"."""
    sa, sb = _stems(a), _stems(b)
    if not sa or not sb:
        return "new"
    j = len(sa & sb) / len(sa | sb)
    na, nb = _numbers(a), _numbers(b)
    if j >= SAME_OVERLAP and na == nb:
        return "same"
    # Scientific text often states different values under different conditions ("100 C at 1 atm", "120 C at 2 atm"),
    # so a conflict needs CONFLICT_OVERLAP shared words: the same statement with another number.
    if j >= CONFLICT_OVERLAP and na and nb and na != nb and _same_conditions(na, nb):
        return "conflict"
    return "new"


# ------------------------------------------------------------------------------------------------- the gate
@dataclass
class Fact:
    doc: int  # index of the passage in the input list
    source: str  # an independent-source key (identifier or host)
    text: str
    position: int  # sentence position in its passage
    score: float  # BM25 relevance to the question
    cls: str
    K: int = 0


@dataclass
class GateResult:
    texts: dict[int, str]  # passage index -> admitted text (in original sentence order); absent: nothing admitted
    facts: list[Fact] = field(default_factory=list)
    sentences_in: int = 0
    chars_in: int = 0
    chars_out: int = 0
    quarantined: int = 0  # K == 0
    blocked: int = 0  # K <= -1
    irrelevant: int = 0  # not selected by relevance

    @property
    def admitted(self) -> int:
        return sum(1 for f in self.facts if f.K >= 1)

    def summary(self) -> dict[str, Any]:
        return {"sentences_in": self.sentences_in, "admitted": self.admitted, "quarantined": self.quarantined,
                "blocked": self.blocked, "irrelevant": self.irrelevant, "chars_in": self.chars_in,
                "chars_out": self.chars_out,
                "saved_pct": round(100 * (1 - self.chars_out / self.chars_in), 1) if self.chars_in else 0.0}


def _bm25(query: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> list[float]:
    n = len(docs)
    if not n or not query:
        return [0.0] * n
    avg = sum(len(d) for d in docs) / n or 1.0
    df = Counter(t for d in docs for t in set(d))
    q = Counter(query)
    out = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t, qn in q.items():
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += qn * idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        out.append(s)
    return out


def _source_key(p: dict[str, Any], i: int) -> str:
    for k in ("doi", "pmid", "arxiv_id", "url", "title"):
        v = p.get(k)
        if v:
            return f"{k}:{str(v).strip().lower()}"
    return f"doc:{i}"


def gate(query: str, passages: list[dict[str, Any]], budget_chars: int = 6000, text_key: str = "passage_text",
         classify: Callable[[dict[str, Any]], str] | None = None) -> GateResult:
    """Compress `passages` to the sentences relevant to `query` (within `budget_chars`) and admit only K >= 1.

    Each passage is a dict with its text under `text_key` and, optionally, `doi` / `url` / `title` (the source key),
    `source_class`, `evidence_level`, `retracted`. `classify` maps a passage to a key of SOURCE_WEIGHTS.
    """
    classify = classify or passage_class
    q = tokens(query)
    facts: list[Fact] = []
    sentences_in = chars_in = 0
    raw: list[tuple[int, int, str, str, str]] = []
    for i, p in enumerate(passages):
        text = str(p.get(text_key) or "")
        chars_in += len(text)
        cls = classify(p)
        if cls not in SOURCE_WEIGHTS:
            raise ValueError(f"unknown source class {cls!r}; expected one of {sorted(SOURCE_WEIGHTS)}")
        src = _source_key(p, i)
        for pos, s in enumerate(split_sentences(text)):
            sentences_in += 1
            if len(s) >= MIN_SENTENCE_CHARS:
                raw.append((i, pos, s, cls, src))
    scores = _bm25(q, [tokens(s) for _, _, s, _, _ in raw])
    for (i, pos, s, cls, src), sc in zip(raw, scores, strict=True):
        facts.append(Fact(doc=i, source=src, text=s, position=pos, score=sc, cls=cls))

    # Relevance: the best sentences overall, at most PER_PASSAGE_MAX_SENTENCES per passage, until the budget is spent.
    ranked = sorted((f for f in facts if f.score > 0), key=lambda f: -f.score)
    chosen: list[Fact] = []
    used = 0
    per_doc: Counter[int] = Counter()
    for f in ranked:
        if per_doc[f.doc] >= PER_PASSAGE_MAX_SENTENCES or used + len(f.text) > budget_chars:
            continue
        chosen.append(f)
        per_doc[f.doc] += 1
        used += len(f.text) + 1
    irrelevant = sentences_in - len(chosen)

    # K: own weight, plus corroboration from other independent sources, minus reliable conflicts.
    for f in chosen:
        f.K = SOURCE_WEIGHTS[f.cls]
    for a_i, a in enumerate(chosen):
        for b in chosen[a_i + 1:]:
            if a.source == b.source:
                continue  # two pages of one source are one source
            rel = relate(a.text, b.text)
            wa, wb = SOURCE_WEIGHTS[a.cls], SOURCE_WEIGHTS[b.cls]
            if rel == "same":
                a.K += wb
                b.K += wa
            elif rel == "conflict":
                if wb > 0:
                    a.K -= wb
                if wa > 0:
                    b.K -= wa

    texts: dict[int, str] = {}
    by_doc: dict[int, list[Fact]] = {}
    for f in chosen:
        if f.K >= 1:
            by_doc.setdefault(f.doc, []).append(f)
    for doc, fs in by_doc.items():
        texts[doc] = " ".join(f.text for f in sorted(fs, key=lambda f: f.position))
    return GateResult(texts=texts, facts=chosen, sentences_in=sentences_in, chars_in=chars_in,
                      chars_out=sum(len(t) for t in texts.values()),
                      quarantined=sum(1 for f in chosen if f.K == 0),
                      blocked=sum(1 for f in chosen if f.K <= -1), irrelevant=irrelevant)


# ------------------------------------------------------------------------------------------------- paradox guard
_SELF_REFERENTIAL = re.compile(
    r"\b(?:this (?:statement|sentence) is (?:false|a lie|not true)|will you answer [\"']?no[\"']? to this question"
    r"|i am lying right now|the next statement is true\W+the previous statement is false)\b",
    re.I,
)


def is_self_referential(query: str) -> bool:
    """A self-referential prompt ("this statement is false") has no grounding context (K = 0): answer it without
    retrieval or a model call."""
    return bool(_SELF_REFERENTIAL.search(query or ""))
