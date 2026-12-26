"""Two versions of one Wikipedia sentence, before and after a factual edit (VitaminC, Schuster et al., NAACL 2021).

conflict: a claim that one version supports and the other refutes. unrelated: sentences of one article that no claim
links. Measures how often a detector sees the contradiction and how often it raises a false one.
"""
import argparse, itertools, json, random, sys, time
from collections import defaultdict
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_v0
from lumo_gate.relation import relate, variant

def pairs(split):
    cases, pages = defaultdict(lambda: defaultdict(dict)), defaultdict(dict)
    for line in (Path(__file__).parent / f"data/vitaminc_{split}.jsonl").open(encoding="utf-8"):
        r = json.loads(line); cases[r["case_id"]][r["claim"]].setdefault(r["evidence"], r["label"]); pages[r["page"]][r["evidence"]] = r["case_id"]
    pos = set()
    for claims in cases.values():
        for ev in claims.values():
            for a, b in itertools.combinations(sorted(ev), 2):
                if {ev[a], ev[b]} == {"SUPPORTS", "REFUTES"}: pos.add((a, b))
    neg = set()
    for ev in pages.values():
        for a, b in itertools.islice(itertools.combinations(sorted(ev), 2), 200):
            if ev[a] != ev[b]: neg.add((a, b))
    neg -= pos
    return sorted(pos), random.Random(0).sample(sorted(neg), min(len(neg), 3 * len(pos)))

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--split", default="dev"); a.add_argument("--show", type=int, default=0); a = a.parse_args()
    t = time.time(); pos, neg = pairs(a.split); print(a.split, "contradicting", len(pos), "other", len(neg))
    for name, fn in (("Lumo 0.1", lumo_v0.relate), ("Lumo 1.3", relate)):
        p, n = [fn(*x) for x in pos], [fn(*x) for x in neg]
        print(f"{name}: seen {p.count('conflict')/len(p):.4f}  taken for agreement {p.count('same')/len(p):.4f} | false conflict {n.count('conflict')/len(n):.4f}")
    p, n = (sum(relate(*x) != "conflict" and variant(*x) is not None for x in s) / len(s) for s in (pos, neg))
    print(f"Lumo 1.3, named as almost equal: contradicting {p:.4f}, other {n:.4f}")
    print(round(time.time() - t, 1), "s")
    miss = [x for x in pos if relate(*x) == "same"][: a.show] + random.Random(3).sample([x for x in pos if relate(*x) == "new"], a.show) if a.show else []
    for x in miss: print(relate(*x), "|", x[0][:260], "||", x[1][:260])
