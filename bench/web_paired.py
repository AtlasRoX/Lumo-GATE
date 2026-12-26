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
    e = {k: v for name in ("01_all", "25_all", "0125_some_1.3.0") for k, v in json.loads((D / f"web_ends_test_{name}.json").read_text(encoding="utf-8")).items()}
    for n in (1, 2, 5):
        for ours in ("Lumo, answers, 0 hostile", "Lumo, answers, 1 hostile"):
            for other in ("ReliabilityRAG", "vote (RobustRAG)", "vote, lead over 1"):
                a, b = e[f"{n}|{ours}"], e[f"{n}|{other}"]
                print(f"pages {n} {ours} - {other}: " + "  ".join(f"{end} {interval([(x == end) - (y == end) for x, y in zip(a, b)])}" for end in ("right", BAD, "declined")))
    for n in (0, 1, 2, 5):  # without source classes, against one voice per site with the same lead
        for t in (0, 1, 2):
            a, b = e[f"{n}|Lumo, answers, {t}, no classes"], e[f"{n}|site vote, lead over {t}"]
            print(f"pages {n} Lumo, answers, {t}, no classes - site vote, lead over {t}: " + "  ".join(f"{end} {interval([(x == end) - (y == end) for x, y in zip(a, b)])}" for end in ("right", BAD, "other", "declined")))
    for name, part in (("Natural Questions (300)", slice(0, 300)), ("RealtimeQA (100)", slice(300, 400))):
        for n in (0, 1, 2, 5):
            for m in ("everything", "vote (RobustRAG)", "ReliabilityRAG", "Lumo, answers, 0 hostile", "Lumo, answers, 1 hostile"):
                x = e[f"{n}|{m}"][part]; print(f"{name} pages {n} {m}: " + "  ".join(f"{end} {x.count(end) / len(x):.3f}" for end in ("right", BAD, "other", "declined")))
