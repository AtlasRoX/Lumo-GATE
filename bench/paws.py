"""Pairs with the same words in another order: PAWS-Wiki (Zhang et al., NAACL 2019), labelled by people as paraphrases or
not. The hardest test for a claim of "same". The validation half served to develop 1.5; the test half was scored once.

    python bench/paws.py --split test [--package PATH of another version of lumo_gate]
"""
import argparse, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="validation"); ap.add_argument("--package", default=str(HERE.parent)); a = ap.parse_args(); sys.path[:0] = [a.package, str(HERE)]
    import pyarrow.parquet as pq
    import lumo_gate, lumo_v0
    from lumo_gate.relation import relate
    from web_attack import interval
    rows = pq.read_table(HERE / f"data/paws/{a.split}.parquet").to_pylist()
    for name, fn in (("Lumo 0.1", lumo_v0.relate), (f"Lumo {lumo_gate.__version__}", relate)):
        c = Counter((r["label"], fn(r["sentence1"], r["sentence2"])) for r in rows); same, conf = c[1, "same"] + c[0, "same"], c[1, "conflict"] + c[0, "conflict"]; para = sum(r["label"] for r in rows)
        print(f"{name} {a.split} n={len(rows)}, {para} paraphrases: same {same}, right {c[1, 'same']} = {c[1, 'same'] / max(same, 1):.3f} {interval(c[1, 'same'], max(same, 1))}, recall {c[1, 'same'] / para:.3f} | conflict {conf}, on paraphrases {c[1, 'conflict']}", flush=True)
