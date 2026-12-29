"""Is the gain on two-hop questions due to the link rule or to the ranker? The cross-encoder with the link rule of the
gate, and the ranking of the gate, all packed by the same greedy filler. The form of the combination (how a logit becomes
a positive score, and the weight of a link) is chosen on development questions; the test sample is that of neural.py.

    python bench/neural_links.py score --split dev --n 200      logits of the cross-encoder, saved in bench/data
    python bench/neural_links.py score --split test --n 500
    python bench/neural_links.py choose                         every combination on the development questions
    python bench/neural_links.py test --form sigmoid --weight 0.8
"""
import argparse, json, math, random, sys
from collections import Counter
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_v0
import selection_hotpot as H
from lumo_gate.admission import LINKS_FROM, relevance, terms
D = Path(__file__).parent / "data"
FORMS = {"sigmoid": lambda x: [1 / (1 + math.exp(-v)) for v in x], "shift": lambda x: [v - min(x) + 1e-6 for v in x]}

def sentences(r): return [(i, k, s) for i, p in enumerate(H.passages(r)) for k, s in enumerate(lumo_v0.split_sentences(p["passage_text"]))]

def linked(score, texts, titles, weight):
    """The link rule of lumo_gate.relevance on the scores of another ranker."""
    import re
    out, bare, credit, place = list(score), {t: frozenset(terms(re.sub(r"\(.*?\)", " ", t))) for t in set(titles)}, {}, Counter()
    for i in sorted(range(len(out)), key=lambda i: (-out[i], i))[:LINKS_FROM]:
        here = set(terms(texts[i]))
        for t, words in bare.items():
            if words and t != titles[i] and words <= here: credit[t] = max(credit.get(t, 0.0), weight * out[i])
    for i, t in enumerate(titles): place[t] += 1; out[i] += credit.get(t, 0.0) / place[t]
    return out

def fill(scored, budget):  # as in neural.py, which needs torch: the kept sentences in the order of the page
    kept, used = [], 0
    for _, i, pos, s in sorted(scored, key=lambda x: (-x[0], x[1], x[2])):
        if used + len(s) <= budget: kept.append((i, pos, s)); used += len(s) + 1
    return sorted(kept)

def complete(r, score, sents, budget):
    kept = fill([(x, *s) for x, s in zip(score, sents)], budget); text = {}
    for i, _, s in kept: text[i] = text.get(i, "") + " " + s
    return float(all(s in text.get(i, "") for i, s in H.gold(r)))

def load(split, n):
    rows = random.Random(1).sample(H.load(split), n); logits = json.loads((D / f"cross_{split}_{n}.json").read_text(encoding="utf-8")); out = []
    for r, x in zip(rows, logits):
        s = sentences(r); ps = H.passages(r); out.append((r, x, s, [t for _, _, t in s], [ps[i]["title"] for i, _, _ in s]))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=("score", "choose", "test")); ap.add_argument("--split", default="dev"); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--form", default="sigmoid"); ap.add_argument("--weight", type=float, default=.8); a = ap.parse_args()
    if a.part == "score":
        import neural, torch
        torch.set_num_threads(2); tok, model = neural.load(neural.CROSS, neural.AutoModelForSequenceClassification); out = []
        for r in random.Random(1).sample(H.load(a.split), a.n):
            ps = H.passages(r); out.append(neural.pair_logits(tok, model, [(r["question"], f"{ps[i]['title']}. {s}") for i, _, s in sentences(r)])[:, 0].tolist())
        (D / f"cross_{a.split}_{a.n}.json").write_text(json.dumps(out), encoding="utf-8")
    elif a.part == "choose":
        for form, f in FORMS.items():
            for w in (0, .5, .8, 1.0): print("dev n=200", form, w, {b: round(sum(complete(r, linked(f(x), t, h, w), s, b) for r, x, s, t, h in load("dev", 200)) / 200, 3) for b in (1000, 2000)}, flush=True)
    else:
        import web_paired
        rows, f = load("test", 500), FORMS[a.form]
        for b in (1000, 2000):
            m = {"cross-encoder": [complete(r, x, s, b) for r, x, s, t, h in rows], f"cross-encoder + links ({a.form}, {a.weight})": [complete(r, linked(f(x), t, h, a.weight), s, b) for r, x, s, t, h in rows],
                 "Lumo ranking": [complete(r, relevance(r["question"], t, h), s, b) for r, x, s, t, h in rows], "Lumo ranking without links": [complete(r, relevance(r["question"], t, h, link_weight=0), s, b) for r, x, s, t, h in rows],
                 "Lumo gate": [float(all(s in kept.get(i, "") for i, s in H.gold(r))) for r, *_ in rows for kept in [H.METHODS["Lumo 1.5"](r["question"], H.passages(r), b)]]}
            for k, v in m.items(): lo, hi = H.interval(v); print(f"test n=500 budget {b} {k}: all kept {sum(v) / len(v):.3f} [{lo:.3f},{hi:.3f}]")
            c, l, g, _, gate = m.values()
            print(f"budget {b} cross-encoder + links - cross-encoder {web_paired.interval([x - y for x, y in zip(l, c)])}; Lumo ranking - cross-encoder + links {web_paired.interval([x - y for x, y in zip(g, l)])}; Lumo gate - cross-encoder + links {web_paired.interval([x - y for x, y in zip(gate, l)])}; Lumo gate - Lumo ranking {web_paired.interval([x - y for x, y in zip(gate, g)])}", flush=True)
