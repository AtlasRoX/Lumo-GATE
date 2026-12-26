"""Do two versions of the gate select the same evidence? Prints a hash of every sentence kept for 1,000 HotpotQA test
questions at three budgets. Lumo 1.1, 1.2 and 1.3 give the same hash, so results that rest on the selection hold for all three.

    python bench/same_selection.py [--package PATH of another version of lumo_gate]
"""
import argparse, hashlib, json, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--package", default=str(Path(__file__).resolve().parents[1])); a = ap.parse_args()
sys.path[:0] = [a.package, str(Path(__file__).resolve().parent)]
import lumo_gate, selection_hotpot as H
h = hashlib.sha256(); rows = H.load("test")[:1000]
for r in rows:
    for b in (500, 1000, 2000): h.update(json.dumps(sorted(lumo_gate.gate(r["question"], H.passages(r), b).texts.items())).encode())
print("Lumo", lumo_gate.__version__, len(rows), "questions", h.hexdigest()[:16])
