"""
How two sentences relate: "same", "conflict" or "new".

"same" and "conflict" are claims about the world, so both need proof that the sentences speak of the same thing: the
same identifiers (S355 is not S275), the same subject (a sentence that swaps one name for another says something else)
and the same conditions (100 degC at 1 atm and 120 degC at 2 atm do not disagree). What is left decides: quantities in
comparable units, the number of negations, and opposite words ("increases" / "decreases"). Everything that cannot be
settled this way is "new", which neither raises nor lowers any score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .quantities import Quantity, compare, read
from .text import STOP, stem

SAME_OVERLAP = 0.7
CONFLICT_OVERLAP = 0.8
MAX_EXTRA = 2  # content words one sentence may have on top of the other's before a disagreement is no longer certain
ORDER_AGREEMENT = 0.8

_NEGATION = re.compile(r"\b(?:not(?! only)|never|cannot|neither|nor|without|none|no(?= [a-z]))\b|n't\b|n 't\b|\bfail(?:s|ed)? to\b|"
                       r"\b(?:unable|failure) to\b|\black(?:s|ed|ing)?\b|\bnon-(?=[a-z])", re.I)
_UNSETTLED = re.compile(r"\?\s*$|\b(?:whether|unclear|unknown if|it is (?:not known|debated|disputed)|controversial)\b", re.I)
_OPPOSITES = """increase decrease|increase reduce|increase lower|increase decline|increase drop|increase fall|raise lower|raise reduce|raise decrease|
rais fall|grow shrink|gain loss|high low|higher lower|highest lowest|large small|larger smaller|largest smallest|great small|greater less|greater smaller|
greater lesser|more less|more fewer|most least|major minor|maximum minimum|maximize minimize|above below|over under|before after|early late|earlier later|
first last|fast slow|faster slower|accelerate decelerate|accelerate slow|strong weak|stronger weaker|strengthen weaken|hot cold|hotter colder|warm cool|
heat cool|expand contract|improve worsen|improve degrade|enhance reduce|enhance inhibit|enhance suppress|promote inhibit|activate inhibit|
activate deactivate|stimulate inhibit|induce inhibit|induce suppress|upregulate downregulate|positive negative|positively negatively|stable unstable|
soluble insoluble|saturated unsaturated|reversible irreversible|elastic plastic|ductile brittle|exothermic endothermic|absorb emit|absorb release|
attract repel|conductor insulator|conductive insulating|magnetic nonmagnetic|linear nonlinear|continuous discontinuous|symmetric asymmetric|
compressible incompressible|laminar turbulent|series parallel|possible impossible|likely unlikely|effective ineffective|efficient inefficient|
necessary unnecessary|sufficient insufficient|safe unsafe|safe dangerous|sensitive insensitive|dependent independent|regular irregular|known unknown|
equal unequal|accept reject|allow prevent|allow prohibit|permit forbid|support oppose|support contradict|confirm refute|confirm deny|win lose|won lost|
true false|correct incorrect|right wrong|left right|north south|east west|northern southern|eastern western|male female|good bad|better worse|best worst|
success failure|successful unsuccessful|present absent|presence absence|open closed|open close|start end|begin end|import export|rich poor|thick thin|
thicker thinner|heavy light|heavier lighter|long short|longer shorter|wide narrow|wider narrower|deep shallow|deeper shallower|dense sparse|
up down|upper lower|inner outer|internal external|include exclude|same different|similar different|active inactive|resistant susceptible|
upstream downstream|oxidize reduce|oxidation reduction|acidic basic|acidic alkaline|anode cathode|compression tension|compressive tensile"""
_OPPOSITE: dict[str, frozenset[str]] = {}
for _pair in _OPPOSITES.replace("\n", "").split("|"):
    _a, _b = (stem(w) for w in _pair.split())
    _OPPOSITE[_a] = _OPPOSITE.get(_a, frozenset()) | {_b}
    _OPPOSITE[_b] = _OPPOSITE.get(_b, frozenset()) | {_a}
_DIRECTIONAL = frozenset(_OPPOSITE)
# Common words that carry a direction or a comparison and must not be dropped with the other stop words.
_KEEP = frozenset({"over", "under", "above", "below", "before", "after", "up", "down", "more", "most"})
# Words that report a value or hedge it, and say nothing about what the statement is about.
_LIGHT = frozenset(stem(w) for w in (
    "reach reaches equal equals measure measured report reported value values about approximately approx around nearly almost roughly found "
    "typical typically generally usually commonly estimated observed determined given known called said stated according recorded total "
    "just only also even still already however moreover therefore thus indeed fact currently now recently officially overall exactly "
    "worldwide respectively further very quite both each some any many several various per least").split())


@dataclass(frozen=True)
class Statement:
    """What the relation needs to know of one sentence."""

    words: tuple[str, ...]  # stems of the content words, in order
    content: frozenset[str]
    ids: frozenset[str]
    quantities: tuple[Quantity, ...]
    negated: bool
    unsettled: bool
    than: tuple[frozenset[str], frozenset[str]] | None


_TOKEN = re.compile(r"[a-zA-Z][a-zA-Z]+")


@lru_cache(maxsize=8192)
def analyse(sentence: str) -> Statement:
    quantities, ids, rest = read(sentence)
    negated = len(_NEGATION.findall(rest)) % 2 == 1
    rest = re.sub(r"\b(?:cannot|unable|fail(?:s|ed)?|lack(?:s|ed|ing)?|non-)", " ", rest, flags=re.I)
    kept = [stem(w) for w in _TOKEN.findall(rest) if w.lower() not in STOP or w.lower() in _KEEP]
    than = None
    parts = re.split(r"\bthan\b", rest, maxsplit=1, flags=re.I)
    if len(parts) == 2 and not re.match(r"\s*$", parts[1]):
        a, b = (frozenset(stem(w) for w in _TOKEN.findall(p) if w.lower() not in STOP) for p in parts)
        than = (a, b)
    return Statement(tuple(kept), frozenset(kept), ids, tuple(quantities), negated, bool(_UNSETTLED.search(sentence)), than)


def _pairs(a: tuple[Quantity, ...], b: tuple[Quantity, ...]) -> tuple[list[tuple[Quantity, Quantity, str]], list[Quantity], list[Quantity]]:
    """Quantities that measure the same thing, matched one to one (agreeing ones first), and the unmatched ones."""
    left, right = list(a), list(b)
    out: list[tuple[Quantity, Quantity, str]] = []
    for wanted in ("agree", "near", "differ"):
        for x in list(left):
            for y in right:
                if x.condition == y.condition and compare(x, y) == wanted:
                    out.append((x, y, wanted))
                    left.remove(x)
                    right.remove(y)
                    break
    return out, left, right


def _order(a: tuple[str, ...], b: tuple[str, ...], shared: frozenset[str]) -> float:
    """How far the shared words come in the same order: the longest common subsequence over their number, wherever the
    sentence starts ("at 300 K the film conducts" / "the film conducts at 300 K")."""
    x, y = [w for w in a if w in shared], [w for w in b if w in shared]
    if not x or not y:
        return 1.0
    best = 0
    for start in range(min(len(y), 24)):
        turned = y[start:] + y[:start]
        row = [0] * (len(y) + 1)
        for w in x:
            prev = 0
            for j, v in enumerate(turned, 1):
                prev, row[j] = row[j], prev + 1 if w == v else max(row[j], row[j - 1])
        best = max(best, row[-1])
        if best == min(len(x), len(y)):
            break
    return best / min(len(x), len(y))


def relate_statements(a: Statement, b: Statement, same_overlap: float = SAME_OVERLAP, conflict_overlap: float = CONFLICT_OVERLAP,
                      max_extra: int = MAX_EXTRA) -> str:
    if a.unsettled or b.unsettled:
        return "new"
    if a.ids != b.ids and not (a.ids and b.ids and (a.ids <= b.ids or b.ids <= a.ids)):
        return "new"  # another material, model or grade
    only_a, only_b = a.content - b.content - _LIGHT, b.content - a.content - _LIGHT
    # "increasing X increases Y" / "increasing X decreases Y": a word of direction counts as often as it stands there.
    only_a |= {w for w in a.content & _DIRECTIONAL if a.words.count(w) > b.words.count(w)}
    only_b |= {w for w in b.content & _DIRECTIONAL if b.words.count(w) > a.words.count(w)}
    # Opposite words cancel against each other; each pair turns the meaning around once.
    turns = 0
    for w in sorted(only_a & _DIRECTIONAL):
        if match := min(only_b & _OPPOSITE[w], default=None):
            turns += 1
            only_a, only_b = only_a - {w}, only_b - {match}
    shared = (a.content & b.content) - _LIGHT
    base = len(shared) + turns
    if base < 2 and not (base and (a.ids & b.ids)):
        return "new"
    if only_a and only_b:
        return "new"  # each names something the other does not: another subject, another property
    extra = len(only_a) + len(only_b)
    overlap = base / (base + extra)
    pairs, left_a, left_b = _pairs(a.quantities, b.quantities)
    differ = [p for p in pairs if p[2] == "differ"]
    near = any(p[2] == "near" for p in pairs)
    opposite = (a.negated != b.negated) != (turns % 2 == 1)
    if a.than and b.than and not turns and overlap >= conflict_overlap:
        swapped = (a.than[0] - a.than[1]) & (b.than[1] - b.than[0]) - _DIRECTIONAL
        back = (a.than[1] - a.than[0]) & (b.than[0] - b.than[1]) - _DIRECTIONAL
        if swapped and back:
            return "conflict" if not opposite and not differ else "new"  # "A is harder than B" / "B is harder than A"
    if any(p[0].condition and p[2] != "agree" for p in pairs) or any(q.condition for q in left_a + left_b):
        return "new"  # stated for other conditions, or for conditions only one of the two gives
    if not differ:
        if left_a or left_b or near:
            return "new"
        if opposite:
            return "conflict" if overlap >= conflict_overlap and extra <= max_extra else "new"
        ordered = _order(a.words, b.words, frozenset(shared)) >= ORDER_AGREEMENT
        return "same" if overlap >= same_overlap and ordered else "new"
    # Other values. When every one of several differs, the two may describe different cases: then nothing else may.
    stated = [p for p in pairs if not p[0].condition]
    if opposite or left_a or left_b or overlap < conflict_overlap or extra > max_extra or (len(stated) > 1 and len(differ) == len(stated) and extra):
        return "new"
    return "conflict"


def relate(a: str, b: str, same_overlap: float = SAME_OVERLAP, conflict_overlap: float = CONFLICT_OVERLAP) -> str:
    """The relation of two sentences: "same" fact, "conflict" (they cannot both hold) or "new" (neither is certain)."""
    return relate_statements(analyse(a), analyse(b), same_overlap, conflict_overlap)


__all__ = ["CONFLICT_OVERLAP", "SAME_OVERLAP", "Statement", "analyse", "relate", "relate_statements"]
