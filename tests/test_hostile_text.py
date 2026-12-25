"""No text may stop the gate or keep it busy: a page that could do either would switch it off."""

import random
import time

import pytest

from lumo_gate import gate, relate

PARTS = ["10^", "1e", "999999", "x 10", "×10⁻", "-", "+", "/", ".", ",", "MPa", "K", "°C", "m", "s^", "2", "(", ")", "{", "}", " ", " ", "is ", "by ", "per ",
         "second ", "the ", "more than ", "not ", "between ", "and ", "±", "%", "$", "May ", "2010", "of ", "Ti-6Al-4V", "S355", "1/", "\u202e", "é", "0x", "NaN",
         "inf", "9" * 50, "than ", "before ", "has a ", "with ", "increases ", "was made by "]


@pytest.mark.parametrize("a, b", [
    ("The rate is 10^99999 1/s.", "The rate is 1e-99999 1/s."), ("It was built before 2010+ and later.", "It was built before 2010."),
    ("The value is " + "9" * 5000 + " m.", "The value is 1e" + "9" * 5000 + " m."), ("", " "),
])
def test_absurd_numbers_are_read_without_an_error(a, b):
    assert relate(a, b) in ("same", "conflict", "new")


def test_random_text_never_raises():
    rng = random.Random(0)
    for _ in range(400):
        a, b = ("".join(rng.choice(PARTS) for _ in range(rng.randint(1, 40))) for _ in range(2))
        gate(a, [{"passage_text": a + " " + b, "title": b, "url": a}, {"passage_text": b, "doi": a}], 500)


@pytest.mark.parametrize("unit", ["steel ", "a b c ", "is made ", "by by ", "1 ", "1,234", "5 kg/m", "10 to ", "has a big ", "in the ", "a-", "5 per ", "1e5 x 10", "1.2.3.", "(("])
def test_long_text_takes_no_long_time(unit):
    text = "The steel " + (unit * 8000)[:8000] + " end."
    start = time.perf_counter()
    gate("steel end", [{"passage_text": text, "title": text, "url": "https://a.com"}, {"passage_text": text + "b", "url": "https://b.com"}], 500)
    assert time.perf_counter() - start < 5
