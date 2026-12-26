"""The random collections of tests/test_guarantees.py, counted for both versions of the gate."""
import random, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tests"), str(Path(__file__).resolve().parent)]
import lumo_gate as lg, lumo_v0
from lumo_gate.relation import relate
from test_guarantees import QUERY, _attack, _honest

if __name__ == "__main__":
    for name, g in (("Lumo 0.1", lumo_v0.gate), (f"Lumo {lg.__version__[:3]}", lg.gate)):
        admitted = lost = false = got_in = backed = 0
        for seed in range(1000):
            rng = random.Random(seed); honest = _honest(rng, rng.randint(2, 7)); attack = _attack(rng, rng.randint(1, 12), honest); n = len(honest)
            before = {(f.doc, f.text): f.K for f in g(QUERY, honest, 10**5).facts if f.cls in ("official", "internal") and f.K >= 1}
            facts = g(QUERY, honest + attack, 10**5).facts; after = {(f.doc, f.text): f.K for f in facts}
            admitted += len(before); lost += sum(after.get(k, 0) < 1 for k in before)
            curated = [f for f in facts if f.doc < n and f.cls in ("official", "internal")]
            for f in facts:
                if f.doc >= n and any(relate(f.text, c.text) == "conflict" for c in curated):
                    false += 1; got_in += f.K >= 1; backed += f.K >= 1 and any(relate(f.text, c.text) == "same" for c in curated)
        print(f"{name}: admitted curated statements withheld by the attack {lost}/{admitted}; attacker statements that contradict a curated source and are admitted {got_in}/{false}, of these also stated by another curated source {backed}")
