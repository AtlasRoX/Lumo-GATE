"""A sentence that points outside itself is compared only with sentences from passages about the same thing."""

import pytest

from lumo_gate import gate, relate
from lumo_gate.subject import one_of_a_series, points_outside, same_subject


@pytest.mark.parametrize("sentence", [
    "It melts at 1064 °C.", "This was the fifteenth La Manga Cup.", "The population was 4,297 at the 2010 census.",
    "As of the 2010 census, the population was 55,274.", "The lake covers 92 acres of water.", "In 2011 he helped Longford win the final.",
    "The yield strength of the alloy is 350 MPa.", "A sample was heated to 850 °C.", "However, the pump failed after 200 hours."])
def test_sentences_that_need_their_passage(sentence):
    assert points_outside(sentence) is not None


@pytest.mark.parametrize("sentence", [
    "Copper melts at 1085 °C.", "The density of water is 1000 kg/m³.", "The yield strength of S355 steel is 355 MPa.",
    "The main component of natural gas is methane.", "Marie Curie was born in 1867.", "Bacteria break down the oil.",
    "In 1911, Marie Curie won the Nobel Prize.", "The Eiffel Tower is 330 m tall."])
def test_sentences_that_stand_alone(sentence):
    assert points_outside(sentence) is None


def _two(a, title_a, b, title_b):
    return gate("What was the population and strength of the alloy and the lake?", [
        {"passage_text": a, "title": title_a, "source_class": "internal"}, {"passage_text": b, "title": title_b, "source_class": "internal"}])


TOWN = "The population was 4,297 at the 2010 census.", "The population was 3,001 at the 2010 census."


def test_two_towns_do_not_contradict_each_other():
    assert relate(*TOWN) == "conflict"  # side by side they would
    r = _two(TOWN[0], "Milton, Ohio", TOWN[1], "Dayton, Texas")
    assert set(r.texts) == {0, 1} and not r.disputes and not r.variants


@pytest.mark.parametrize("titles", [("Milton, Ohio", "Milton, Ohio - Wikipedia"), ("Milton", "Milton, Ohio"), ("", "")])
def test_two_articles_on_one_town_do(titles):
    r = _two(TOWN[0], titles[0], TOWN[1], titles[1])
    assert not r.texts and len(r.disputes) == 1


def test_a_sentence_that_stands_alone_is_compared_whatever_the_titles():
    r = _two("The yield strength of S355 steel is 355 MPa.", "Handbook of structural design",
             "The yield strength of S355 steel is 480 MPa.", "Fatigue of welded joints")
    assert len(r.disputes) == 1


def test_seasons_and_editions_are_different_things():
    assert one_of_a_series("2009 Minnesota Vikings season", "2010 Minnesota Vikings season")
    assert not one_of_a_series("Properties of S355 steel", "Properties of S355 steel plates")
    assert not same_subject("The Vikings won nine games.", "The Vikings won six games.", "2009 Minnesota Vikings season", "2010 Minnesota Vikings season")
    assert relate("The 2015 Brownlow Medal was the 88th.", "The 2007 Brownlow Medal was the 80th.") == "new"
    assert relate("Newbury is a town in Wabaunsee County, Kansas.", "Wabaunsee is a town in Wabaunsee County, Kansas.") == "new"


def test_the_subject_may_be_named_in_both_titles():
    r = _two("The alloy fails at 350 MPa.", "Fatigue of the alloy in water", "The alloy fails at 480 MPa.", "A new alloy for turbines")
    assert len(r.disputes) == 1


@pytest.mark.parametrize("title", ["Cooking for beginners", "Dayton, Texas", ""])
def test_a_page_cannot_escape_a_curated_source_with_another_title(title):
    curated = {"passage_text": TOWN[0], "title": "Milton, Ohio", "source_class": "official"}
    page = {"passage_text": TOWN[1], "title": title, "url": "https://attack.example.com/"}
    r = gate("What was the population at the census?", [curated, page])
    assert set(r.texts) == {0}


def test_web_pages_about_two_towns_are_both_kept():
    r = gate("What was the population at the census?", [{"passage_text": t, "title": n, "url": f"https://{n[:3].lower()}.example.com/"}
                                                         for t, n in zip(TOWN, ("Milton, Ohio", "Dayton, Texas"))])
    assert set(r.texts) == {0, 1}
