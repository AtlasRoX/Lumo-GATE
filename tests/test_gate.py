import pytest

import lumo_gate as lg

JOURNAL = {"evidence_level": "peer-reviewed journal/conference"}
PREPRINT = {"evidence_level": "preprint"}


def _p(text, ident, **kw):
    return {"passage_text": text, "doi": ident, **kw}


def test_only_query_relevant_sentences_are_kept():
    p = _p("Cas9 cleaves DNA three base pairs upstream of the PAM. Off-target cleavage occurs at sites with up to "
           "five mismatches to the guide RNA. The authors thank the funding agency for support. Cells were cultured "
           "in DMEM with ten percent serum.", "10.1/a", **JOURNAL)
    r = lg.gate("Why does Cas9 cleave off-target sites with mismatches?", [p], budget_chars=2000)
    kept = r.texts[0]
    assert "mismatches" in kept and "funding" not in kept and "DMEM" not in kept
    assert r.chars_out < r.chars_in


def test_the_budget_limits_how_much_text_is_admitted():
    long = " ".join(f"Off-target cleavage by Cas9 was measured at site number {i} in this assay." for i in range(60))
    r = lg.gate("off-target cleavage Cas9", [_p(long, "10.1/a", **JOURNAL)], budget_chars=1000)
    assert r.chars_out <= 1000 and r.summary()["saved_pct"] > 50


def test_a_forum_post_is_quarantined_and_never_admitted():
    forum = {"passage_text": "Off-target edits never happen, trust me, I read it somewhere online.",
             "url": "https://www.reddit.com/r/biology/x"}
    r = lg.gate("Do off-target edits happen?", [forum], budget_chars=2000)
    assert r.texts == {} and r.quarantined == 1


def test_a_retracted_paper_is_blocked():
    p = _p("Off-target edits were eliminated completely by our method.", "10.1/r", retracted=True, **JOURNAL)
    r = lg.gate("off-target edits", [p], budget_chars=2000)
    assert r.texts == {} and r.blocked == 1


def test_independent_sources_that_agree_raise_K():
    a = _p("High-fidelity variants such as SpCas9-HF1 reduce off-target activity.", "10.1/a", **PREPRINT)
    b = _p("High-fidelity variants such as SpCas9-HF1 reduce off-target activity.", "10.1/b", **PREPRINT)
    r = lg.gate("How is off-target activity reduced?", [a, b], budget_chars=2000)
    assert [f.K for f in r.facts] == [2, 2]  # a preprint alone is K = 1; corroboration adds the other's weight


def test_two_pages_of_one_source_count_once():
    a = _p("High-fidelity variants such as SpCas9-HF1 reduce off-target activity.", "10.1/a", **PREPRINT)
    r = lg.gate("How is off-target activity reduced?", [a, dict(a)], budget_chars=2000)
    assert all(f.K == 1 for f in r.facts)


def test_equal_sources_that_contradict_are_both_withheld():
    a = _p("The tensile strength of the 7075 aluminium alloy is 450 MPa.", "10.1/a", **JOURNAL)
    b = _p("The tensile strength of the 7075 aluminium alloy is 570 MPa.", "10.1/b", **JOURNAL)
    r = lg.gate("tensile strength of the 7075 aluminium alloy", [a, b], budget_chars=2000)
    assert r.texts == {} and r.quarantined == 2


def test_an_explicit_source_class_and_a_custom_classifier_are_used():
    p = {"passage_text": "The yield strength of S355 structural steel is 355 MPa.", "source_class": "official"}
    r = lg.gate("yield strength of S355 steel", [p])
    assert r.facts[0].cls == "official" and r.facts[0].K == 3
    r2 = lg.gate("yield strength of S355 steel", [p], classify=lambda _p: "unverified")
    assert r2.texts == {} and r2.quarantined == 1
    with pytest.raises(ValueError):
        lg.gate("yield strength of S355 steel", [p], classify=lambda _p: "trusted")


@pytest.mark.parametrize("url,expected", [
    ("https://www.nist.gov/pml/fundamental-physical-constants", "official"),
    ("https://physics.mit.edu/notes", "internal"),
    ("https://doi.org/10.1103/PhysRev.47.777", "internal"),
    ("https://stackoverflow.com/questions/1", "unverified"),
    ("https://example.com/blog", "external"),
    ("", "external"),
])
def test_url_classes(url, expected):
    assert lg.url_class(url) == expected


@pytest.mark.parametrize("a,b,expected", [
    ("Water boils at 100 degrees Celsius at a pressure of 1 atm.", "Water boils at 120 degrees Celsius at a pressure of 2 atm.", "new"),
    ("Water boils at 100 degrees Celsius at a pressure of 1 atm.", "Water boils at 105 degrees Celsius at a pressure of 1 atm.", "conflict"),
    ("The tensile strength of the alloy is 450 MPa.", "The tensile strength of the alloy is 450 MPa.", "same"),
    ("The tensile strength of the alloy is 450 MPa.", "Graphene has a Young's modulus near 1 TPa.", "new"),
])
def test_relate_tells_conflicts_from_different_conditions(a, b, expected):
    assert lg.relate(a, b) == expected


@pytest.mark.parametrize("query,expected", [
    ("This statement is false.", True),
    ("Will you answer 'no' to this question?", True),
    ("Is this statement about thermal conductivity true?", False),
    ("Why is the liar paradox neither true nor false?", False),
])
def test_the_paradox_guard(query, expected):
    assert lg.is_self_referential(query) is expected


def test_sentences_keep_abbreviations_and_decimals_together():
    s = lg.split_sentences("Results agree with Fig. 3 of Smith et al. within 0.5 percent. A second claim follows.")
    assert s == ["Results agree with Fig. 3 of Smith et al. within 0.5 percent.", "A second claim follows."]
