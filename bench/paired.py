"""Paired bootstrap of the difference between Lumo 1.0 and each other ranking, on the questions of neural.py: which
sentences are kept (paired.py test 500) and how well the reader answers (paired.py test 500 read).
The files it needs are written by neural.py."""
import json, random, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import selection_hotpot as H

def interval(d):
    rng = random.Random(0); m = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(2000))
    return f"{sum(d) / len(d):+.3f} [{m[50]:+.3f},{m[1949]:+.3f}]"

def reader(split, n):
    saved = json.loads((Path(__file__).parent / f"results/read_{split}_{n}_1000.json").read_text(encoding="utf-8"))
    ours = saved["Lumo 1.0"]["f1s"]; print("questions", len(ours))
    for name, x in saved.items():
        if name != "Lumo 1.0": print(f"F1 Lumo 1.0 - {name}: {interval([a - b for a, b in zip(ours, x['f1s'])])}")

def judge(r, t): return float(all(s in t.get(i, "") for i, s in H.gold(r)))

if __name__ == "__main__":
    split, n = sys.argv[1], int(sys.argv[2])
    if sys.argv[3:] == ["read"]: sys.exit(reader(split, n))
    rows = random.Random(1).sample(H.load(split), n)
    saved = {k: [{int(i): s for i, s in x.items()} for x in v] for k, v in json.loads((Path(__file__).parent / f"results/cache_{split}_{n}.json").read_text(encoding="utf-8")).items()}
    for key, texts in saved.items():
        name, b = key.split("|"); d = [judge(r, H.METHODS["Lumo 1.0"](r["question"], H.passages(r), int(b))) - judge(r, t) for r, t in zip(rows, texts)]
        print(f"budget {b}: Lumo 1.0 - {name}: {interval(d)}")
