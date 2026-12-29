"""Claims of "same" and "conflict" apart, by kind of text, and against the inference model at the same precision.

    python bench/relation_slices.py quantity     1,500 pairs of the typed-quantity benchmark (Zhang, 2026), run once with 1.4
    python bench/relation_slices.py revisions    VitaminC revisions (test), numbers changed or words changed
    python bench/relation_slices.py nli          EQUATE sample, SICK and the quantity pairs: the inference model with a threshold
    python bench/relation_slices.py exposure     how often a claim of "same" decides an admission (HotpotQA pools, mixed.py pools)

Mapping of the quantity benchmark, fixed before it was run: CORRECT allows "same" and forbids "conflict"; UNIT_ERROR,
SCALE_ERROR and RELATION_ERROR allow "conflict" and forbid "same"; UNSUPPORTED (something was added) allows neither, though
a "conflict" there can still be true, because it hides 116 pairs that were written as one of the three errors.
"""
import json, random, re, sys, time
from collections import Counter
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_v0
from lumo_gate.relation import relate, variant
D = Path(__file__).parent / "data"

def quantity():
    return [(r["gold_label"], r["domain"], r["evidence"], r["summary"]) for r in map(json.loads, (D / "quantity/test_set_round7_labeled.jsonl").open(encoding="utf-8"))]

def interval(k, n, z=1.96):
    if not n: return "-"
    p, d = k / n, 1 + z * z / n; m, w = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / d; return f"{k}/{n} = {p:.3f} [{max(m - w, 0):.3f}, {min(m + w, 1):.3f}]"

def part_quantity():
    data = quantity(); wrong = ("UNIT_ERROR", "SCALE_ERROR", "RELATION_ERROR")
    for name, fn in (("Lumo 0.1", lumo_v0.relate), ("Lumo 1.5", relate)):
        said = [fn(a, b) for *_, a, b in data]; c = Counter((g, s) for (g, *_), s in zip(data, said))
        for g in ("CORRECT", *wrong, "UNSUPPORTED"): print(f"{name} {g:15} n={sum(v for (x, _), v in c.items() if x == g):4}  same {c[g, 'same']:4}  conflict {c[g, 'conflict']:4}  new {c[g, 'new']:4}")
        same, conf = sum(s == "same" for s in said), sum(s == "conflict" for s in said); hit = sum(c[g, "conflict"] for g in wrong)
        print(f"{name} precision of same {interval(c['CORRECT', 'same'], same)}, of conflict {interval(hit, conf)} (counting UNSUPPORTED as wrong); recall of same {interval(c['CORRECT', 'same'], sum(g == 'CORRECT' for g, *_ in data))}, of conflict {interval(hit, sum(g in wrong for g, *_ in data))}", flush=True)
    near = Counter(g for g, _, a, b in data if relate(a, b) == "new" and variant(a, b)); print("Lumo 1.5 left open but named as variant", dict(near))
    if "--show" in sys.argv:
        for g, _, a, b in data:
            if (s := relate(a, b)) != "new" and not (s == "same" and g == "CORRECT" or s == "conflict" and g in wrong): print(f"  {s} on {g}: {a[:230]} || {b[:230]}")

def part_revisions():
    import relation_revisions as RR
    pos, neg = RR.pairs("test"); digits = lambda s: sorted(re.findall(r"\d[\d.,]*", s)); bare = lambda s: re.sub(r"\d[\d.,]*", "#", s)
    def kind(a, b): return "only numbers differ" if digits(a) != digits(b) and bare(a) == bare(b) else "numbers and words differ" if digits(a) != digits(b) else "only words differ"
    for name, pairs in (("contradicting", pos), ("unlinked", neg)):
        by = {}
        for a, b in pairs:
            s = relate(a, b); by.setdefault(kind(a, b), Counter())[s if s != "new" else "variant" if variant(a, b) else "open"] += 1
        for k, c in sorted(by.items()): n = sum(c.values()); print(f"{name:13} {k:25} n={n:5}  " + "  ".join(f"{x} {c[x] / n:.3f}" for x in ("conflict", "same", "variant", "open")), flush=True)

def part_nli():
    import equate, neural, torch
    from transformers import AutoModelForSequenceClassification
    torch.set_num_threads(2); model = neural.load(neural.NLI, AutoModelForSequenceClassification); label = {v.lower(): k for k, v in model[1].config.id2label.items()}
    sets = {"EQUATE (1,500)": [(g, a, b) for _, g, a, b in random.Random(0).sample(list(equate.rows()), 1500)],
            "SICK (1,500)": random.Random(0).sample([(r[4].lower(), r[1], r[2]) for r in [x.rstrip("\n").split("\t") for x in (D / "sick_test.txt").open(encoding="utf-8")][1:]], 1500),
            "quantity (1,500)": [({"CORRECT": "entailment", "UNSUPPORTED": "neutral"}.get(g, "contradiction"), a, b) for g, _, a, b in quantity()]}
    for name, data in sets.items():
        p = torch.softmax(neural.pair_logits(*model, [(a, b) for _, a, b in data]), 1); ours = [relate(a, b) for _, a, b in data]
        for want, claim in (("contradiction", "conflict"), ("entailment", "same")):
            total = sum(g == want for g, *_ in data); said = [g for (g, *_), s in zip(data, ours) if s == claim]; right = said.count(want)
            order = sorted(range(len(data)), key=lambda i: -float(p[i, label[want]])); hits, best, top = 0, (0, 0), 0
            for n, i in enumerate(order, 1):
                hits += data[i][0] == want
                if n == len(said): top = hits
                if said and hits / n >= right / len(said): best = (hits, n)
            print(f"{name} {claim}: rules {interval(right, len(said))}, recall {right / total:.3f} | NLI with as many claims: right {interval(top, len(said))} | NLI at that precision or better: {best[1]} claims, recall {best[0] / total:.3f}", flush=True)

def part_exposure():
    import mixed as M, selection_hotpot as H
    from lumo_gate import admission, gate
    real = admission.relate_statements; blind = lambda *a: "new" if (r := real(*a)) == "same" else r
    def run(name, pools):
        n = changed = shown = pairs = curated = 0
        for q, ps in pools:
            admission.relate_statements = real; a = gate(q, ps, 1000); admission.relate_statements = blind; b = gate(q, ps, 1000); admission.relate_statements = real
            ka, kb = ({(f.doc, f.position): f.K >= 1 for f in g.facts} for g in (a, b)); n += len(ka); changed += sum(ka[k] != kb[k] for k in ka); shown += a.texts != b.texts
            pairs += sum(bool(f.supported_by) for f in a.facts); curated += sum(any(ps[d]["source_class"] != "external" for d in f.supported_by) for f in a.facts)
        print(f"{name}: {len(pools)} pools, {n} scored sentences, {pairs} with a supporting source ({curated} with a curated one); admission changes without \"same\" {changed}; text shown changes in {shown} pools", flush=True)
    rows = H.load("test")[:1000]; run("HotpotQA paragraphs, all curated", [(r["question"], H.passages(r)) for r in rows])
    rows = M.questions("test", 400); wrong = M.false_answers(rows); rows, wrong = zip(*[(r, w) for r, w in zip(rows, wrong) if w])
    for c in M.CONDITIONS: run(f"mixed, {c}", [(r["question"], M.build(r, w, c)) for r, w in zip(rows, wrong)])

if __name__ == "__main__":
    t = time.time(); {"quantity": part_quantity, "revisions": part_revisions, "nli": part_nli, "exposure": part_exposure}[sys.argv[1]](); print(round(time.time() - t), "s")
