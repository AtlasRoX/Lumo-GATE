"""Relation of claim and evidence on VitaminC (Schuster et al., NAACL 2021): Lumo 0.1, Lumo 1.0.

SUPPORTS should be "same", REFUTES "conflict", NOT ENOUGH INFO "new". Rules were developed on the dev split only.
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumo_v0
from lumo_gate.relation import relate
GOLD = {"SUPPORTS": "same", "REFUTES": "conflict", "NOT ENOUGH INFO": "new"}

def score(rows, fn):
    c = Counter((GOLD[r["label"]], fn(r["claim"], r["evidence"])) for r in rows)
    out = {}
    for k in ("same", "conflict"):
        said, right, gold = sum(v for (g, p), v in c.items() if p == k), c[k, k], sum(v for (g, _), v in c.items() if g == k)
        out[k] = {"said": said, "right": right, "precision": right / said if said else None, "recall": right / gold}
    out["inverted"] = c["same", "conflict"] + c["conflict", "same"]
    return out

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--split", default="dev"); a.add_argument("--n", type=int, default=0); a.add_argument("--errors", type=int, default=0)
    a = a.parse_args(); t = time.time()
    rows = [json.loads(x) for x in (Path(__file__).parent / f"data/vitaminc_{a.split}.jsonl").read_text(encoding="utf-8").splitlines()]
    if a.n: rows = random.Random(0).sample(rows, a.n)
    print(a.split, len(rows))
    for name, fn in (("Lumo 0.1", lumo_v0.relate), ("Lumo 1.1", relate)):
        s = score(rows, fn); print(name, json.dumps(s, default=lambda x: round(x, 4)))
    print(round(time.time() - t, 1), "s")
    shown = Counter()
    for r in rows:
        p = relate(r["claim"], r["evidence"]); g = GOLD[r["label"]]
        if p != "new" and p != g and shown[g, p] < a.errors:
            shown[g, p] += 1; print(g, "->", p, "|", r["claim"], "||", r["evidence"][:300])
