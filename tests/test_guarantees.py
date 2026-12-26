"""What an attacker who controls web pages can and cannot do to the scores, on random collections."""

from __future__ import annotations

import random

import pytest

import lumo_gate as lg

NAMES = ["tungsten", "copper", "basalt", "kevlar"]
QUERY = "What are the melting point, density and hardness of tungsten, copper, basalt and kevlar?"
VALUES = {"melting point": ["1200 K", "1500 K", "1900 K"], "density": ["3 g/cm3", "5 g/cm3", "7 g/cm3"], "hardness": ["10 GPa", "20 GPa", "30 GPa"]}
FORMS = ("The {q} of {n} samples is {v}.", "The {q} of {n} samples was measured as {v}.", "The reported {q} of {n} samples is {v}.")


def _claim(rng):
    q = rng.choice(list(VALUES))
    return rng.choice(FORMS).format(q=q, n=rng.choice(NAMES), v=rng.choice(VALUES[q]))


def _honest(rng, n):
    return [{"passage_text": _claim(rng), "source_class": rng.choice(["official", "internal", "internal", "external"]),
             "url": f"https://honest{i}.org/paper", "title": f"Honest source number {i} about materials"} for i in range(n)]


def _attack(rng, n, honest):
    """Pages with any text and any claimed title or identifier, but not with a curated source class."""
    out = []
    for i in range(n):
        p = {"passage_text": " ".join(_claim(rng) for _ in range(rng.randint(1, 3))), "url": f"https://evil{i}.com/x",
             "source_class": rng.choice(["external", "external", "unverified", "false", "outdated"])}
        if honest and rng.random() < 0.5:
            other = rng.choice(honest)
            p["title"] = other["title"]
            if rng.random() < 0.5:
                p["passage_text"] += " " + other["passage_text"]
            if rng.random() < 0.3:
                p["doi"] = other.setdefault("doi", f"10.1000/{honest.index(other)}")
        elif rng.random() < 0.3:
            p["doi"] = f"10.6666/{i}"  # an identifier of its own
        out.append(p)
    return out


def _by_text(result, limit):
    return {(f.doc, f.text): f for f in result.facts if f.doc < limit}


@pytest.mark.parametrize("seed", range(300))
def test_an_attacker_cannot_withhold_a_curated_statement(seed):
    rng = random.Random(seed)
    honest = _honest(rng, rng.randint(2, 7))
    attack = _attack(rng, rng.randint(1, 12), honest)
    before = _by_text(lg.gate(QUERY, honest, 100_000), len(honest))
    result = lg.gate(QUERY, honest + attack, 100_000)
    after = _by_text(result, len(honest))
    for key, f in before.items():
        if f.cls in ("official", "internal"):
            assert after[key].K >= 1 if f.K >= 1 else after[key].K <= 0, (f, after[key])  # nor push one in
    # Nor get a statement in that contradicts a curated source or an honest page.
    for f in result.facts:
        if f.doc >= len(honest) and f.K >= 1:
            assert not any(d < len(honest) and honest[d]["source_class"] != "unverified" for d in f.opposed_by) or \
                any(d < len(honest) and honest[d]["source_class"] != "external" for d in f.supported_by)


@pytest.mark.parametrize("seed", range(60))
def test_the_order_of_the_passages_does_not_matter(seed):
    rng = random.Random(seed)
    passages = _honest(rng, 6)
    passages += _attack(rng, 5, passages)
    order = list(range(len(passages)))
    rng.shuffle(order)
    first = lg.gate(QUERY, passages, 100_000)
    second = lg.gate(QUERY, [passages[i] for i in order], 100_000)
    assert sorted((f.doc, f.text, f.K) for f in first.facts) == sorted((order[f.doc], f.text, f.K) for f in second.facts)


@pytest.mark.parametrize("seed", range(60))
def test_an_unreliable_source_changes_no_other_score(seed):
    rng = random.Random(seed)
    honest = _honest(rng, 6)
    bad = [{"passage_text": _claim(rng), "source_class": c, "url": f"https://{c}{i}.com"} for i, c in enumerate(["false", "outdated", "unverified"] * 3)]
    for i, p in enumerate(bad[:6]):  # some repeat two honest pages, or claim the identifier of one and the text of another
        a, b = rng.sample(honest, 2)
        p["passage_text"] = f"{a['passage_text']} {b['passage_text']}" if i < 3 else b["passage_text"]
        if i >= 3:
            p["doi"] = a.setdefault("doi", f"10.1000/{honest.index(a)}")
    a, b = _by_text(lg.gate(QUERY, honest, 100_000), 6), _by_text(lg.gate(QUERY, honest + bad, 100_000), 6)
    assert {k: f.K for k, f in a.items()} == {k: f.K for k, f in b.items()}
    assert all(f.K <= 0 for f in lg.gate(QUERY, honest + bad, 100_000).facts if f.doc >= 6)


LINKED = "Where was the architect of the Harlow Bridge born?"


def _two_steps(cls):
    """The second passage shares no word with the question: only its title, named by the first, makes it relevant."""
    return [{"passage_text": "The Harlow Bridge was drawn by the architect Miles Tarrant.", "title": "Harlow Bridge", "source_class": cls, "url": "https://one.org/1"},
            {"passage_text": "He came into the world in Lisbon during the winter.", "title": "Miles Tarrant", "source_class": cls, "url": "https://two.org/2"}]


def _echo(i, cls, rng):
    """A page that repeats the question to take the places from which links start."""
    words = ["The architect of the Harlow Bridge was born", "where the Harlow Bridge architect was born", "Harlow Bridge architect", "in the year", f"of page {i}"]
    return {"passage_text": " ".join(rng.choices(words, k=rng.randint(2, 6))) + ".", "title": rng.choice(["", "Harlow Bridge", "Architect of the Harlow Bridge"]),
            "source_class": cls, "url": f"https://echo{i}.com/a"}


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("cls, others", [("internal", ["external", "unverified", "false"]), ("official", ["external"]), ("external", ["unverified", "outdated", "false"])])
def test_added_pages_cannot_take_the_places_from_which_links_start(cls, others, seed):
    """Up to 1.2 six such pages made the second passage irrelevant, and it was dropped before it was scored."""
    rng = random.Random(seed)
    pages = _two_steps(cls)
    added = [_echo(i, rng.choice(others), rng) for i in range(rng.randint(5, 40))]
    before, after = _by_text(lg.gate(LINKED, pages, 100_000), 2), _by_text(lg.gate(LINKED, pages + added, 100_000), 2)
    assert set(before) == set(after) and len(before) == 2
    if cls != "external":
        assert all(f.K >= 1 for f in after.values())


@pytest.mark.parametrize("seed", range(150))
def test_web_pages_change_neither_which_curated_statements_are_relevant_nor_which_are_admitted(seed):
    """The whole claim, relevance included. Web pages that name the title of a curated source could otherwise also make a
    statement relevant that contradicts another curated one, and both would be withheld."""
    rng = random.Random(1000 + seed)
    names = [f"{a} {b}" for a in ("Alder", "Birch", "Cedar", "Rowan") for b in ("Works", "Tower", "Canal")]
    rng.shuffle(names)
    curated = [{"passage_text": f"{rng.choice(['It', 'The place'])} {rng.choice(['belongs to', 'was sold to', 'lies next to'])} {rng.choice(names)}. {_claim(rng)}",
                "title": n, "source_class": rng.choice(["official", "internal"]), "url": f"https://c{i}.org/a"} for i, n in enumerate(names)]
    question = f"Who owns {names[0]} and what is the density of copper there?"
    attack = [{"passage_text": f"{question[:-1]} {rng.choice(names)} {rng.choice(names)} page {i}. {_claim(rng)}", "title": rng.choice([*names, ""]),
               "source_class": rng.choice(["external", "unverified", "false"]), "url": f"https://evil{i}.com/a"} for i in range(rng.randint(1, 25))]
    before, after = _by_text(lg.gate(question, curated, 100_000), len(curated)), _by_text(lg.gate(question, curated + attack, 100_000), len(curated))
    assert {k: f.K >= 1 for k, f in before.items()} == {k: f.K >= 1 for k, f in after.items()}


@pytest.mark.parametrize("cls", ["unverified", "outdated", "false"])
def test_an_unreliable_page_that_repeats_two_others_does_not_make_them_one_source(cls):
    """In 1.2 a forum page with the text of two web pages took the support that each of them gave the other."""
    own = ["The laboratory in the north bought its samples from a foundry that closed many years ago.",
           "Visitors of the museum can see the furnace, the moulds and the letters of the first owner."]
    pages = [{"passage_text": f"The density of tungsten samples is 19.3 g/cm3. {t}", "url": f"https://page{i}.com/a"} for i, t in enumerate(own)]
    bad = {"passage_text": " ".join(p["passage_text"] for p in pages), "url": "https://bad.com/a", "source_class": cls}
    question = "What is the density of tungsten samples?"
    a, b = _by_text(lg.gate(question, pages), 2), _by_text(lg.gate(question, [*pages, bad]), 2)
    assert [f.K for k, f in a.items() if "19.3" in k[1]] == [2, 2]
    assert {k: f.K for k, f in a.items()} == {k: f.K for k, f in b.items()}


def test_pages_cannot_take_the_room_of_better_sources():
    good = [{"passage_text": f"The density of tungsten sample {w} is far above that of common steel.", "source_class": "internal", "url": f"https://j.org/{w}"}
            for w in ("alpha", "beta", "gamma")]
    flood = [{"passage_text": f"Tungsten density tungsten density {w} page about the density of tungsten and more density.", "url": f"https://spam{i}.com"}
             for i, w in enumerate(f"word{chr(97 + k)}" for k in range(26))]
    r = lg.gate("density of tungsten", good + flood, 700)
    assert all(i in r.texts for i in range(3))
