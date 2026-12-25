"""Everyday sentences written by others: the test set of SICK (Marelli et al., LREC 2014), 4,927 pairs about people and
animals with a label from a crowd. Never used in development; run once with the final rules of 1.1.

    python bench/sick.py [--package PATH of another version of lumo_gate]
"""
import sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [sys.argv[2] if sys.argv[1:2] == ["--package"] else str(HERE.parent), str(HERE)]
import lumo_gate, lumo_v0
from lumo_gate.relation import relate

if __name__ == "__main__":
    rows = [x.rstrip("\n").split("\t") for x in (HERE / "data/sick_test.txt").open(encoding="utf-8")][1:]
    for name, fn in (("Lumo 0.1", lumo_v0.relate), (f"Lumo {lumo_gate.__version__}", relate)):
        c = Counter((r[4], fn(r[1], r[2])) for r in rows); said = Counter(fn_ for _, fn_ in c.elements())
        print(f"{name}: n={len(rows)} conflict said {said['conflict']} right {c['CONTRADICTION', 'conflict']} (of {sum(r[4] == 'CONTRADICTION' for r in rows)}; neutral {c['NEUTRAL', 'conflict']}, entailed {c['ENTAILMENT', 'conflict']})"
              f" | same said {said['same']} right {c['ENTAILMENT', 'same']} (of {sum(r[4] == 'ENTAILMENT' for r in rows)}; neutral {c['NEUTRAL', 'same']}, contradiction {c['CONTRADICTION', 'same']})")
