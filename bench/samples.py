"""The current rules on the samples that the inference model was scored on (neural.py relate --split test --n 2000 and
equate.py --nli), without running the model again."""
import json, random, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import equate, relation_revisions as RR, relation_vitaminc as RV
from lumo_gate.relation import relate

if __name__ == "__main__":
    rows = [json.loads(x) for x in (Path(__file__).parent / "data/vitaminc_test.jsonl").open(encoding="utf-8")]
    print("VitaminC claims, 2,000:", json.dumps(RV.score(random.Random(0).sample(rows, 2000), relate), default=lambda x: round(x, 3)))
    pos, neg = RR.pairs("test"); p, n = ([relate(*x) for x in random.Random(0).sample(s, 1000)] for s in (pos, neg))
    print(f"revisions, 1,000 + 1,000: seen {p.count('conflict') / 1000:.3f} taken for agreement {p.count('same') / 1000:.3f} | false conflict {n.count('conflict') / 1000:.3f}")
    pairs = random.Random(0).sample(list(equate.rows()), 1500)
    equate.show("EQUATE 1500", pairs, [relate(a, b) for *_, a, b in pairs])
