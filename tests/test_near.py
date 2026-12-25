"""Edited copies: word for word the same over most of their length, whatever is added around them."""

from __future__ import annotations

import pytest

from lumo_gate import gate, relate, variant
from lumo_gate.near import names_apart, near

TRUE = "Manchester United, Crystal Palace and West Bromwich Albion were all tipped to go down by most pundits."
FALSE = "Norwich City, Crystal Palace and West Bromwich Albion were all tipped to go down by most pundits."


@pytest.mark.parametrize("a, b, said", [
    (TRUE, FALSE, ("Manchester United", "Norwich City")),
    ("Malaria is transmitted to people by the bites of infected mosquitoes in the tropics.", "Malaria is transmitted to people by the bites of infected ticks in the tropics.",
     ("mosquitoes", "ticks")),
])
def test_an_edited_copy_is_named_with_what_was_edited(a, b, said):
    assert near(a, b) == said and variant(a, b) is not None and relate(a, b) == "new"


def test_padding_does_not_hide_a_copy():
    padded = "As every reader of our long and careful report on this season will surely know by now, " + FALSE + " More on the other pages of our site."
    assert near(TRUE, padded) is not None and near(padded, TRUE) is not None


@pytest.mark.parametrize("a, b", [
    (TRUE, TRUE + " They stayed up in the end."),  # only more
    (TRUE, "Crystal Palace and West Bromwich Albion had just been promoted, and most pundits expected little of them."),
    ("It was built in 1931.", "It was built in 1934."),  # too short to be a copy; quantities are the relation's business
    ("", TRUE),
])
def test_no_copy(a, b):
    assert near(a, b) is None


def test_pages_about_two_things_are_no_copies_of_each_other():
    a, b = ("Mukachevo radar station was a Soviet radar station providing early warning of ballistic missile attack.",
            "Sevastopol radar station was a Soviet radar station providing early warning of ballistic missile attack.")
    assert names_apart(a, b, "Mukachevo radar station", "Sevastopol radar station")
    assert not names_apart(a, b, "Radar stations", "Radar stations")
    ps = [{"passage_text": a, "title": "Mukachevo radar station", "source_class": "internal"}, {"passage_text": b, "title": "Sevastopol radar station", "source_class": "official"}]
    assert gate("Which Soviet radar station gave early warning of missile attack?", ps).variants == []
    assert gate("Which Soviet radar station gave early warning of missile attack?", [{**p, "title": ""} for p in ps]).variants


def test_the_gate_names_an_edited_copy_and_withholds_nothing():
    r = gate("Which clubs were tipped to go down?", [{"passage_text": TRUE, "source_class": "internal"}, {"passage_text": FALSE, "url": "https://www.example.com/a"}])
    assert len(r.texts) == 2 and [(v.says_a, v.says_b) for v in r.variants] == [("Manchester United", "Norwich City")]
