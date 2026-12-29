"""What each part of the relation contributes, on the six STEM sets together and on real revisions."""
import dataclasses, random, sys
from collections import Counter
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_v0, relation_revisions, stem_holdout_1, stem_holdout_2, stem_holdout_3, stem_holdout_4, stem_holdout_5, stem_relate
from lumo_gate import relation as R

SAVED = {k: getattr(R, k) for k in ("analyse", "compare", "_ordered", "_OPPOSITE", "_reversed", "_in_order", "_attributes", "role", "excluded_predicates", "_one_fact")}
def change(**fields): return lambda s: dataclasses.replace(SAVED["analyse"](s), **fields)
def bare(a, b):  # the written numbers alone, whatever the unit
    x, y = a.text.split()[0].rstrip("%"), b.text.split()[0].rstrip("%"); return "agree" if x == y else "differ"
PARTS = {"all rules": {}, "without units": {"compare": bare}, "without names and grades": {"analyse": change(ids=frozenset())},
         "without negation": {"analyse": change(negated=False)}, "without opposite words": {"_OPPOSITE": {}, "_reversed": lambda a, b: False},
         "without word order": {"_ordered": lambda *a: True}, "without one sentence form": {"_in_order": lambda t: t},
         "without parts told apart": {"_attributes": lambda t: frozenset()},
         "without the test for one fact": {"_one_fact": lambda *a: True},
         "without exclusive words": {"role": lambda t: None, "excluded_predicates": lambda a, b: False}}

if __name__ == "__main__":
    stem = [(g, a, b) for _, _, g, a, b in stem_relate.pairs()] + [x[1:] for m in (stem_holdout_1, stem_holdout_2, stem_holdout_3, stem_holdout_4, stem_holdout_5) for x in m.pairs()]
    pos, neg = relation_revisions.pairs("dev"); pos, neg = random.Random(0).sample(pos, 3000), random.Random(0).sample(neg, 3000)
    def show(name, fn):
        c = Counter("right" if (r := fn(a, b)) == g else "abstained" if r == "new" else "wrong" for g, a, b in stem); n = len(stem)
        p, q = [fn(*x) for x in pos], [fn(*x) for x in neg]
        print(f"{name:28} STEM ({n}): right {c['right'] / n:.3f} wrong {c['wrong'] / n:.3f} | revisions: seen {p.count('conflict') / 3000:.3f} taken for agreement {p.count('same') / 3000:.3f} false {q.count('conflict') / 3000:.4f}", flush=True)
    show("Lumo 0.1", lumo_v0.relate)
    for name, patch in PARTS.items():
        for k, v in {**SAVED, **patch}.items(): setattr(R, k, v)
        SAVED["analyse"].cache_clear(); show(name, R.relate)
