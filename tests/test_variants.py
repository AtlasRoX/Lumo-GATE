"""Relations added in 1.1: words that exclude each other, the one thing that fits a description, opposites that name a
thing, spelling, number words, dates of events, exact counts; and sentences that say almost the same."""

import pytest

from lumo_gate import gate, relate, variant

PAIRS = [
    ('The capital of Australia is Canberra.',
     'The capital of Australia is Sydney.', 'conflict'),
    ('Mercury is a liquid at room temperature.',
     'Mercury is a solid at room temperature.', 'conflict'),
    ('Mercury is a liquid at room temperature.',
     'Mercury is a liquid at high temperature.', 'new'),
    ('The most abundant gas in air is nitrogen.',
     'The most abundant gas in air is oxygen.', 'conflict'),
    ('Nitrogen is the most abundant gas in air.',
     'Oxygen is the most abundant gas in air.', 'conflict'),
    ('Nitrogen is the most abundant gas in air.',
     'The most abundant gas in air is oxygen.', 'conflict'),
    ('Nitrogen is the most abundant gas in air.',
     'The most abundant gas in air is nitrogen.', 'same'),
    ('One of the most abundant gases in air is nitrogen.',
     'One of the most abundant gases in air is oxygen.', 'new'),
    ('Air contains nitrogen.',
     'Air contains oxygen.', 'new'),
    ('The main component of natural gas is methane.',
     'The main component of natural gas is ethane.', 'conflict'),
    ('The main component of natural gas is methane.',
     'The main component of biogas is ethane.', 'new'),
    ('The main cause of failure is corrosion.',
     'The main cause of failure is rust.', 'new'),
    ('The largest city in India is Bombay.',
     'The largest city in India is a port.', 'new'),
    ('The dolphin is a mammal.',
     'The dolphin is a fish.', 'conflict'),
    ('Basalt is an igneous rock.',
     'Basalt is a sedimentary rock.', 'conflict'),
    ('The sample is solid and liquid.',
     'The sample is solid and gas.', 'new'),
    ('The vapour pressure of the liquid increases with temperature.',
     'The vapor pressure of the liquid increases with temperature.', 'same'),
    ('Iron is oxidised by oxygen.',
     'Oxygen oxidizes iron.', 'same'),
    ('The mixture is homogeneous.',
     'The mixture is heterogeneous.', 'conflict'),
    ('The measurement is accurate.',
     'The measurement is inaccurate.', 'conflict'),
    ('The glacier retreats every year.',
     'The glacier advances every year.', 'conflict'),
    ('Curie discovered radium in the ore.',
     'Curie covered radium in the ore.', 'new'),
    ('Mars is the only planet with this feature.',
     'Venus is the only planet with this feature.', 'conflict'),
    ('The hottest planet in the Solar System is Venus.',
     'The hottest planet in the Solar System is Mercury.', 'conflict'),
    ('The hottest planet in the Solar System is Venus.',
     'The hottest planet in the Solar System is not Mercury.', 'new'),
    ('Influenza is viral.',
     'Influenza is bacterial.', 'conflict'),
    ('The film was directed by Smith.',
     'The film was directed by Jones.', 'new'),
    ('The two largest cities are Rome.',
     'The two largest cities are Milan.', 'new'),
    ('Fluorine is the most electronegative element.',
     'Oxygen is the most electronegative element.', 'conflict'),
    ('The pressure at the inlet is 3 bar.',
     'The pressure at the outlet is 3 bar.', 'new'),
    ('The pressure at the top is low.',
     'The pressure at the bottom is low.', 'new'),
    ('Hypertension increases the risk of stroke.',
     'Hypotension increases the risk of stroke.', 'new'),
    ('Prokaryotes contain ribosomes.',
     'Eukaryotes contain ribosomes.', 'new'),
    ('The temperature inside the furnace is stable.',
     'The temperature outside the furnace is stable.', 'new'),
    ('Acute exposure damages the liver.',
     'Chronic exposure damages the liver.', 'new'),
    ('Heating changes the volume.',
     'Cooling changes the volume.', 'new'),
    ('The anode is made of zinc.',
     'The cathode is made of zinc.', 'new'),
    ('Oxidation occurs at high temperature.',
     'Reduction occurs at high temperature.', 'new'),
    ('Conductors contain free electrons.',
     'Insulators contain free electrons.', 'new'),
    ('The input voltage is stable.',
     'The output voltage is stable.', 'new'),
    ('Winds from the north bring rain.',
     'Winds from the south bring rain.', 'new'),
    ('Males have larger horns.',
     'Females have larger horns.', 'new'),
    ('Oxidation occurs at the anode.',
     'Oxidation occurs at the cathode.', 'conflict'),
    ('Heat flows from hot to cold.',
     'Heat flows from cold to hot.', 'conflict'),
    ('The reaction is exothermic.',
     'The reaction is endothermic.', 'conflict'),
    ('Copper is a conductor.',
     'Copper is an insulator.', 'conflict'),
    ('The sun rises in the east.',
     'The sun rises in the west.', 'conflict'),
    ('High temperatures damage the seal.',
     'Low temperatures damage the seal.', 'new'),
    ('Among the members, fifteen states have signed the agreements.',
     'Among the members, sixteen states have signed the agreements.', 'conflict'),
    ('Among the members, fifteen states have signed the agreements.',
     'Among the members, 15 states have signed the agreements.', 'same'),
    ('The rod carries sixty-five bolts.',
     'The rod carries sixty-six bolts.', 'conflict'),
    ('The turbine has twenty-one blades.',
     'The turbine has 21 blades.', 'same'),
    ('About two hundred thousand people live there.',
     'About 200,000 people live there.', 'same'),
    ('Fantastic Four was released in the United States on July 21, 2005.',
     'Fantastic Four was released in the United States on July 8, 2005.', 'conflict'),
    ('The film was released on July 21, 2005.',
     'The film was released in July 2005.', 'new'),
    ('The film was released on July 21, 2005.',
     'The film was released in August 2005.', 'conflict'),
    ('As of 2015 the student body stood at around 700, the majority living on campus.',
     'As of 2015 the student body stood at around 840, the majority living on campus.', 'conflict'),
    ('60,386 cases have been confirmed.',
     '60,391 cases have been confirmed.', 'new'),
    ('60,000 cases have been confirmed.',
     '60,391 cases have been confirmed.', 'same'),
    ('The sample was measured at 300 K on 4 March 2020.',
     'The sample was measured at 400 K on 4 March 2020.', 'new'),
    ('The bridge was opened in 1932 and carries 160,000 vehicles.',
     'The bridge was opened in 1935 and carries 160,000 vehicles.', 'conflict'),
    ('Revenue was 5 million in 2009.',
     'Revenue was 7 million in 2010.', 'new'),
    ('The yield strength is 355 MPa.',
     'The yield strength is 0.356 GPa.', 'same'),
    ('The 2014 survey covered 120 lakes.',
     'The 2019 survey covered 150 lakes.', 'new'),
    ('The 1500 samples were tested in 12 days.',
     'The 1500 samples were tested in 20 days.', 'conflict'),
    ('The beam is made of oak.',
     'The beam is made of oak and steel.', 'new'),
    ('Enzyme A activates enzyme B.',
     'Enzyme B activates enzyme A.', 'new'),
    ('Enzyme A activates enzyme B.',
     'Enzyme B is activated by enzyme A.', 'same'),
    ('Vitamin C is soluble in water.',
     'Vitamin D is soluble in water.', 'new'),
    ('Vitamin C is soluble in water.',
     'Vitamin C is insoluble in water.', 'conflict'),
    ('Hepatitis B is caused by a virus.',
     'Hepatitis C is caused by a virus.', 'new'),
    ('Sample A failed at 300 MPa.',
     'Sample B failed at 200 MPa.', 'new'),
    ('The film was made by Smith.',
     'The film was made by Smith.', 'same'),
    ('Point A lies above the line.',
     'Point B lies below the line.', 'new'),
]


@pytest.mark.parametrize(("a", "b", "expected"), PAIRS)
def test_relation(a, b, expected):
    assert relate(a, b) == expected
    assert relate(b, a) == expected


@pytest.mark.parametrize(("a", "b", "says"), [
    ("The film was directed by John Smith.", "The film was directed by Peter Jones.", ("John Smith", "Peter Jones")),
    ("The virus is transmitted by mosquitoes in Africa.", "The virus is transmitted by ticks in Africa.", ("mosquitoes", "ticks")),
    ("60,386 cases of the virus were confirmed.", "60,391 cases of the virus were confirmed.", ("60,386", "60,391")),
])
def test_what_two_almost_equal_sentences_say_differently(a, b, says):
    assert relate(a, b) == "new"
    assert variant(a, b) == says
    assert variant(b, a) == says[::-1]


@pytest.mark.parametrize(("a", "b"), [
    ("The motor turns at 1500 rpm under full load.", "The fan turns at 1500 rpm under full load."),  # another subject
    ("The yield strength of copper is 33 MPa.", "The yield strength of aluminium is 95 MPa."),
    ("The yield strength of S355 steel is 355 MPa.", "The yield strength of S690 steel is 690 MPa."),
    ("The seal fails in hot water.", "The seal fails in hot water and steam."),  # one says more
    ("The pump was built by Smith.", "Methane burns in air."),
    ("The pump was built by Smith in Leeds.", "The pump was built by Smith in Leeds."),
])
def test_no_variant(a, b):
    assert variant(a, b) is None and variant(b, a) is None


CURATED = {"passage_text": "Yellow fever is transmitted by mosquitoes in tropical Africa.", "source_class": "internal", "doi": "10.1000/a"}
WEB = {"passage_text": "Yellow fever is transmitted by ticks in tropical Africa.", "url": "https://health.example.com/fever"}


def test_the_gate_names_variants_and_changes_no_score():
    r = gate("How is yellow fever transmitted?", [CURATED, WEB])
    assert set(r.texts) == {0, 1} and not r.disputes
    assert [(v.says_a, v.says_b) for v in r.variants] in ([("mosquitoes", "ticks")], [("ticks", "mosquitoes")])
    assert r.summary()["variants"] == 1


def test_variants_can_be_held_and_never_cost_a_curated_sentence():
    r = gate("How is yellow fever transmitted?", [CURATED] + [{**WEB, "url": f"https://site{i}.com/"} for i in range(8)], hold_variants=True)
    assert set(r.texts) == {0} and not r.variants
    assert all("differs in a detail" in f.reason for f in r.facts if f.doc)
    alone = gate("How is yellow fever transmitted?", [WEB], hold_variants=True)
    assert set(alone.texts) == {0}


def test_two_curated_variants_are_both_kept():
    r = gate("How is yellow fever transmitted?", [CURATED, {**WEB, "url": "", "doi": "10.1000/b", "source_class": "internal"}], hold_variants=True)
    assert set(r.texts) == {0, 1} and len(r.variants) == 1
