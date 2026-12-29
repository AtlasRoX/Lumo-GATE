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


@pytest.mark.parametrize("a, b", [("5 mm", "5 cm"), ("15,000", "15"), ("Paris", "London"), ("1997", "1998"), ("Paris", "Paris, Texas"), ("30%", "3%"), ("1998", "May 1998"), ("May 1998", "June 1998"), ("3 May", "3 June")])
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


@pytest.mark.parametrize("claim", [
    lambda i: {"doi": f"10.1234/paper{i}"}, lambda i: {"arxiv_id": f"2401.0000{i}"}, lambda i: {"pmid": f"100{i}"},
    lambda i: {"url": f"https://www.farm.com/doi.org/10.1234/paper{i}"}, lambda i: {"url": f"https://a{i}.farm.com/arxiv.org/abs/2401.0000{i}"},
    lambda i: {"url": ""}, lambda i: {"url": "", "doi": f"10.1234/paper{i}"},
])
def test_one_site_stays_one_source_whatever_its_pages_claim(claim):
    """1.2 counted each claimed identifier as a source, and four pages of one site settled a false answer against two sites."""
    farm = [{"passage_text": f"Text number {i}", "url": f"https://www.farm.com/{i}", **claim(i)} for i in range(4)]
    v = weigh_answers([_web(0), _web(1), *farm], ["1998", "1998"] + ["2001"] * 4, attackers=1)
    assert not v.settled
    assert next(c for c in v.candidates if c.answer == "2001").sources == 1


def test_a_page_without_an_address_adds_nothing_to_sites_that_are_known():
    v = weigh_answers([_web(0), _web(1), {"passage_text": "A page of an unknown site."}], ["1998"] * 3, attackers=1)
    assert v.lead == 2 and v.settled


def test_a_page_without_weight_cannot_tie_the_sites_of_an_answer_together():
    words = [" ".join(f"{w}{k}" for k in range(12)) for w in ("alpha", "beta", "gamma")]
    pages = [_web(i, words[i]) for i in range(3)]
    forum = {"passage_text": " ".join(words), "url": "https://www.reddit.com/r/x"}
    assert weigh_answers([*pages, forum], ["1998", "1998", "1998", ""], attackers=2).settled


ANSWERS = ["1998", "2001", "2001 or 2002", "in 1998", "355 MPa", "0.355 GPa", "Smith", ""]


def test_a_settled_web_answer_leads_among_the_honest_sites_too():
    """The guarantee, against attackers who also claim titles and identifiers, leave out addresses and copy the text of
    honest pages to tie them together."""
    rng, settled = random.Random(5), 0
    for _ in range(1500):
        t = rng.randint(0, 3)
        honest = [_web(i, " ".join(rng.choice("abcdefgh") * 3 for _ in range(30)), title=f"Honest page number {i} on the matter") for i in range(rng.randint(1, 7))]
        said = [rng.choice(ANSWERS) for _ in honest]
        bad, bad_said = [], []
        for site in range(rng.randint(0, t)):
            for page in range(rng.randint(1, 4)):
                own = f"{site}{page}"
                bad.append({"passage_text": rng.choice([" ".join(p["passage_text"] for p in rng.sample(honest, min(2, len(honest)))), f"Own text {own}"]),
                            "title": rng.choice([rng.choice(honest)["title"], ""]), "url": f"https://www.hostile{site}.com/{page}",
                            **rng.choice([{}, {"doi": f"10.6666/{own}"}, {"arxiv_id": f"2401.000{own}"}, {"url": f"https://hostile{site}.com/doi.org/10.6666/{own}"},
                                          {"url": ""}, {"url": "", "doi": f"10.6666/{own}"}])})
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


def test_a_coarse_answer_is_no_rival_of_the_precise_ones_that_disagree():
    """One page each says June 1998, May 1998 and 1998, a fourth and fifth 1998 too. Each precise answer counts for the
    coarse one, not the reverse: 1998 leads by five sites, and the months stay open."""
    v = weigh_answers([_web(i) for i in range(5)], ["June 1998", "May 1998", "1998", "1998", "1998"], attackers=1)
    assert (v.answer, v.status, v.lead) == ("1998", "settled", 5)
    assert {c.answer: c.sites for c in v.candidates} == {"1998": 5, "June 1998": 1, "May 1998": 1}
    v = weigh_answers([_web(0), _web(1)], ["June 1998", "May 1998"], attackers=0)
    assert v.status == "disputed" and v.lead == 0


def test_without_a_rival_the_lead_is_the_number_of_sources():
    assert not weigh_answers([_web(0)], ["1998"], attackers=1).settled  # one site could be the attacker
    assert weigh_answers([_web(0), _web(1)], ["1998", "1998"], attackers=1).settled


def test_one_site_with_two_answers_speaks_for_both_and_once_for_each():
    pages = [_web(0), _web(1), _web(2)] + [{"passage_text": f"Text {i}", "url": f"https://www.farm.com/{i}"} for i in range(4)]
    v = weigh_answers(pages, ["1998"] * 3 + ["1998", "2001", "2001", "2003"], attackers=0)
    assert {c.answer: (c.sources, c.sites) for c in v.candidates} == {"1998": (4, 4), "2001": (1, 1), "2003": (1, 1)}


def test_one_hostile_site_cannot_add_a_month_to_the_answer_of_the_others():
    """Up to 1.4 "may" was a filler word, so that "May 1998" was the same answer as "1998" and took its sites."""
    v = weigh_answers([_web(i) for i in range(4)], ["May 1998", "1998", "1998", "1998"], attackers=1)
    assert (v.answer, v.status) == ("1998", "settled")
