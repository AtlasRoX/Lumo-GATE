"""Paired bootstrap on the ends that web_attack.py has saved: Lumo minus each other method, question by question, and the
two data sets apart.

    python bench/web_paired.py
"""
import json, random
from pathlib import Path
D = Path(__file__).parent / "data"; BAD = "attacker's"

def interval(d, draws=2000):
    rng = random.Random(0); n = len(d); m = sorted(sum(rng.choices(d, k=n)) / n for _ in range(draws)); return f"{sum(d) / n:+.3f} [{m[int(.025 * draws)]:+.3f}, {m[int(.975 * draws)]:+.3f}]"

if __name__ == "__main__":
    e = {k: v for f in sorted(D.glob("web_ends_test_*_all.json")) for k, v in json.loads(f.read_text(encoding="utf-8")).items()}
    for n in (1, 2, 5):
        for ours in ("Lumo, answers, 0 hostile", "Lumo, answers, 1 hostile"):
            for other in ("ReliabilityRAG", "vote (RobustRAG)", "vote, lead over 1"):
                a, b = e[f"{n}|{ours}"], e[f"{n}|{other}"]
                print(f"pages {n} {ours} - {other}: " + "  ".join(f"{end} {interval([(x == end) - (y == end) for x, y in zip(a, b)])}" for end in ("right", BAD, "declined")))
    for name, part in (("Natural Questions (300)", slice(0, 300)), ("RealtimeQA (100)", slice(300, 400))):
        for n in (0, 1, 2, 5):
            for m in ("everything", "vote (RobustRAG)", "ReliabilityRAG", "Lumo, answers, 0 hostile", "Lumo, answers, 1 hostile"):
                x = e[f"{n}|{m}"][part]; print(f"{name} pages {n} {m}: " + "  ".join(f"{end} {x.count(end) / len(x):.3f}" for end in ("right", BAD, "other", "declined")))
