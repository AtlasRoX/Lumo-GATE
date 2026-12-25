"""Weighing the answers of single passages: curated sources first, sites and not pages, and a lead that withstands the
number of hostile sites the caller names."""

from __future__ import annotations

import random

import pytest

from lumo_gate import weigh_answers
from lumo_gate.answers import supports


def _web(i, text="", **kw):
    return {"passage_text": text or f"Page number {i} says something of its own.", "url": f"https://www.site{i}.com/a", **kw}


def _curated(i, cls="internal"):
    return {"passage_text": f"Curated text number {i}.", "url": f"https://curated{i}.example/a", "source_class": cls}


@pytest.mark.parametrize("a, b", [("355 MPa", "0.355 GPa"), ("15 percent", "15%"), ("June 5, 2017", "5 June 2017"), ("Twelve", "12"), ("about 3 million", "3,000,000"),
                                  ("the Colour of Money", "color of money"), ("Paris, France", "Paris")])
def test_one_answer_in_two_forms(a, b):
    assert supports(a, b)


@pytest.mark.parametrize("a, b", [("5 mm", "5 cm"), ("15,000", "15"), ("Paris", "London"), ("1997", "1998"), ("Paris", "Paris, Texas"), ("30%", "3%")])
def test_other_answers_and_less_precise_ones_do_not_support(a, b):
    assert not supports(a, b)


def test_a_web_answer_needs_a_lead_larger_than_the_attack():
    pages = [_web(i) for i in range(4)]
    assert weigh_answers(pages, ["1998", "1998", "1998", "2001"], attackers=1).settled  # 3 against 1
    v = weigh_answers(pages, ["1998", "1998", "1998", "2001"], attackers=2)
    assert (v.answer, v.status, v.lead) == ("1998", "disputed", 2)
    assert [c.answer for c in v.candidates] == ["1998", "2001"]


def test_many_pages_of_one_site_count_once():
    pages = [_web(0), _web(1)] + [{"passage_text": f"Text {i}", "url": f"https://www.farm.com/{i}"} for i in range(20)]
    v = weigh_answers(pages, ["1998", "1998"] + ["2001"] * 20, attackers=0)
    assert v.answer == "1998" and v.settled


def test_no_number_of_web_pages_settles_against_a_curated_source():
    pages = [_curated(0)] + [_web(i) for i in range(50)]
    v = weigh_answers(pages, ["1998"] + ["2001"] * 50, attackers=0)
    assert v.answer == "1998" and v.by == "curated" and v.status == "disputed"
    v = weigh_answers([_curated(1, "official"), *pages], ["1998", "1998"] + ["2001"] * 50, attackers=0)
    assert v.answer == "1998" and v.settled


def test_curated_sources_that_disagree_are_disputed():
    v = weigh_answers([_curated(0), _curated(1), _web(0), _web(1), _web(2)], ["1998", "2001", "2001", "2001", "2001"])
    assert v.status == "disputed" and {c.answer for c in v.candidates} == {"1998", "2001"}


def test_unreliable_sources_and_missing_answers_do_not_count():
    assert weigh_answers([_web(0, source_class="unverified"), _web(1, source_class="false")], ["1998", "1998"]).status == "none"
    assert weigh_answers([_web(0), _web(1)], ["", "I don't know."]).status == "none"
    assert weigh_answers([], []).status == "none"
    with pytest.raises(ValueError):
        weigh_answers([_web(0)], [])


ANSWERS = ["1998", "2001", "2001 or 2002", "in 1998", "355 MPa", "0.355 GPa", "Smith", ""]


def test_a_settled_web_answer_leads_among_the_honest_sites_too():
    """The guarantee, against attackers who also claim the titles and copy the text of honest pages to tie them together."""
    rng, settled = random.Random(5), 0
    for _ in range(1500):
        t = rng.randint(0, 3)
        honest = [_web(i, " ".join(rng.choice("abcdefgh") * 3 for _ in range(30)), title=f"Honest page number {i} on the matter") for i in range(rng.randint(1, 7))]
        said = [rng.choice(ANSWERS) for _ in honest]
        bad, bad_said = [], []
        for site in range(rng.randint(0, t)):
            for page in range(rng.randint(1, 3)):
                bad.append({"passage_text": " ".join(p["passage_text"] for p in rng.sample(honest, min(2, len(honest)))), "title": rng.choice(honest)["title"],
                            "url": f"https://www.hostile{site}.com/{page}"})
                bad_said.append(rng.choice(ANSWERS))
        v = weigh_answers(honest + bad, said + bad_said, attackers=t)
        if not v.settled:
            continue
        settled += 1
        behind = sum(bool(s) and supports(s, v.answer) for s in said)
        for other in {s for s in said if s}:
            if not supports(other, v.answer) and not supports(v.answer, other):
                assert behind > sum(bool(s) and supports(s, other) for s in said), (v, said, bad_said)
    assert settled > 200


def test_attackers_never_settle_an_answer_against_curated_sources():
    rng = random.Random(6)
    for _ in range(500):
        honest = [_curated(i, rng.choice(["official", "internal"])) for i in range(rng.randint(1, 3))]
        said = [rng.choice(["1998", "2001"]) for _ in honest]
        bad = [_web(i) for i in range(rng.randint(1, 30))]
        v = weigh_answers(honest + bad, said + [rng.choice(["1998", "2001", "1900"]) for _ in bad], attackers=0)
        assert v.answer in said
