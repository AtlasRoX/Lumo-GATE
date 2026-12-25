"""What the gate reports: disagreements, coverage, budget, and the calibrated relevance threshold."""

import pytest

from lumo_gate import calibrate, gate

STEEL = "The yield strength of S355 steel is 355 MPa."
OTHER = "The yield strength of S355 steel is 480 MPa."


def _p(text, cls, url="https://a.example/1", **kw):
    return {"passage_text": text, "source_class": cls, "url": url, **kw}


def test_two_standards_that_disagree_are_an_open_dispute():
    r = gate("yield strength of S355 steel", [_p(STEEL, "official"), _p(OTHER, "official", "https://b.example/2")])
    assert not r.texts and len(r.open_disputes) == 1
    assert {r.open_disputes[0].a.text, r.open_disputes[0].b.text} == {STEEL, OTHER}


def test_a_dispute_with_a_weaker_source_is_settled():
    r = gate("yield strength of S355 steel", [_p(STEEL, "official"), _p(OTHER, "external", "https://b.example/2")])
    assert list(r.texts) == [0] and len(r.disputes) == 1 and not r.open_disputes
    assert r.facts[0].opposed_by == [1] or r.facts[1].opposed_by == [0]


def test_coverage_names_what_is_missing():
    r = gate("yield strength and fatigue limit of S355 steel", [_p(STEEL, "official")])
    assert 0 < r.coverage < 1 and "fatigue" in r.missing and "yield" not in r.missing


def test_restatements_wait_until_new_facts_are_in():
    ps = [_p(STEEL, "official"), _p("The yield strength of S355 steel is 0.355 GPa.", "internal", "https://b.example/2"),
          _p("Welding lowers the strength of S355 steel near the seam.", "internal", "https://c.example/3")]
    r = gate("yield strength of S355 steel", ps, budget_chars=len(STEEL) + len(ps[2]["passage_text"]) + 1)
    assert sorted(r.texts) == [0, 2]


def test_a_second_opinion_can_decide_what_the_rules_leave_open():
    a, b = "The coating of the blade survives long service.", "The blade coating wears off within weeks."
    ps = [_p(a, "official"), _p(b, "official", "https://b.example/2")]
    assert gate("coating of the blade", ps).admitted == 2
    assert gate("coating of the blade", ps, relation=lambda x, y: "conflict").admitted == 0


def test_an_unknown_source_class_is_an_error():
    with pytest.raises(ValueError, match="unknown source class 'gold'"):
        gate("steel", [_p(STEEL, "official")], classify=lambda p: "gold")


def test_calibration_keeps_the_promised_share():
    words = ["steel", "copper", "zinc", "lead", "iron", "gold", "tin", "silver", "nickel"]
    examples = []
    for i in range(99):
        w = words[i % 9]
        ps = [_p(f"The strength of {w} is known from test number{'' if i % 3 else ' strength'} report.", "internal"),
              _p(f"Some other page about {w} and its many uses in the trade.", "internal")]
        examples.append((f"strength of {w}", ps, lambda d, s, k=i % 5: d == (1 if k == 0 else 0)))
    t = calibrate(examples, 0.1)
    kept = [all(any(f.text == s for f in gate(q, ps, min_relevance=t).facts)
                for d, p in enumerate(ps) for s in [p["passage_text"]] if need(d, s)) for q, ps, need in examples]
    assert 0 < t < 1 and sum(kept) / len(kept) >= 0.9
    assert calibrate(examples, 0.5) > t


def test_calibration_refuses_a_promise_it_cannot_keep():
    good = ("strength of steel", [_p(STEEL, "internal")], lambda d, s: True)
    with pytest.raises(ValueError, match="too few"):
        calibrate([good] * 5, 0.1)
    with pytest.raises(ValueError, match="no threshold keeps"):
        calibrate([("colour of the sky", [_p(STEEL, "internal")], lambda d, s: True)] * 30, 0.1)


def test_a_veto_withholds_and_never_admits():
    ps = [_p(STEEL, "official"), _p("The yield strength of S355 steel falls when it is hot.", "unverified", "https://b.example/2")]
    seen = []
    r = gate("yield strength of S355 steel", ps, veto=lambda f: seen.append(f.doc) or True)
    assert not r.texts and seen == [0] and r.quarantined == 2 and "vetoed" in r.facts[0].reason + r.facts[1].reason
