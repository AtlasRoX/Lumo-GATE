"""Small neural models as baselines, all run locally on the CPU: an embedding ranker, a cross-encoder ranker, an NLI
model as relation, and an extractive reader that answers from the kept text.

    python bench/neural.py rank  --split test --n 1000     sentences ranked by each model, filled up to the budget
    python bench/neural.py relate --split test --n 2000    NLI against the rules on the relation sets
    python bench/neural.py read  --split test --n 1000     answers of one reader from the text each method keeps
"""
import argparse, json, os, random, re, string, sys, time
from collections import Counter
from pathlib import Path
os.environ.setdefault("HF_HOME", str(Path(__file__).parent / "data" / "hf"))
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import torch
from transformers import AutoModel, AutoModelForQuestionAnswering, AutoModelForSequenceClassification, AutoTokenizer
import lumo_v0
import selection_hotpot as H
EMBED, CROSS, NLI, READER = ("sentence-transformers/all-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L6-v2",
                             "cross-encoder/nli-deberta-v3-small", "distilbert/distilbert-base-cased-distilled-squad")
REVISION = {EMBED: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", CROSS: "233902d25c440f23af6f7d6e94d2946bac0bee0a",
            NLI: "fa2804872c3b4bd748f38c0185cc85775361e735", READER: "564e9b582944a57a3e586bbb98fd6f0a4118db7f"}
OUT = Path(__file__).parent / "results"

def load(name, cls):
    return AutoTokenizer.from_pretrained(name, revision=REVISION[name]), cls.from_pretrained(name, revision=REVISION[name]).eval()

def batches(items, size):
    order = sorted(range(len(items)), key=lambda i: len(str(items[i])))
    return [order[i:i + size] for i in range(0, len(order), size)]

@torch.inference_mode()
def embed(tok, model, texts):
    out = torch.zeros(len(texts), model.config.hidden_size)
    for idx in batches(texts, 64):
        x = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256, return_tensors="pt")
        h, m = model(**x).last_hidden_state, x["attention_mask"].unsqueeze(-1)
        out[idx] = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1)
    return out

@torch.inference_mode()
def pair_logits(tok, model, pairs, size=32):
    out = torch.zeros(len(pairs), model.config.num_labels)
    for idx in batches(pairs, size):
        x = tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], padding=True, truncation=True, max_length=256, return_tensors="pt")
        out[idx] = model(**x).logits
    return out

def fill(scored, budget):
    """Best sentences first until the budget is full, returned in original order (as the gate does)."""
    kept, used = [], 0
    for _, i, pos, s in sorted(scored, key=lambda x: (-x[0], x[1], x[2])):
        if used + len(s) <= budget:
            kept.append((i, pos, s)); used += len(s) + 1
    out = {}
    for i, _, s in sorted(kept):
        out[i] = (out.get(i, "") + " " + s).strip()
    return out

def rank(rows, budgets):
    res, spent = {}, Counter()
    et, em = load(EMBED, AutoModel); ct, cm = load(CROSS, AutoModelForSequenceClassification)
    for r in rows:
        ps = H.passages(r); q = r["question"]
        sents = [(i, k, s) for i, p in enumerate(ps) for k, s in enumerate(lumo_v0.split_sentences(p["passage_text"]))]
        texts = [f"{ps[i]['title']}. {s}" for i, _, s in sents]
        t = time.perf_counter(); v = embed(et, em, [q] + texts); a = (v[1:] @ v[0]).tolist(); spent["MiniLM embeddings"] += time.perf_counter() - t
        t = time.perf_counter(); b = pair_logits(ct, cm, [(q, x) for x in texts])[:, 0].tolist(); spent["MiniLM cross-encoder"] += time.perf_counter() - t
        for name, sc in (("MiniLM embeddings", a), ("MiniLM cross-encoder", b)):
            for bud in budgets:
                res.setdefault((name, bud), []).append(fill([(x, *s) for x, s in zip(sc, sents)], bud))
    return res, {k: v / len(rows) for k, v in spent.items()}

def judge(r, texts):
    kept = [s in texts.get(i, "") for i, s in H.gold(r)]
    a = r["answer"].lower()
    return sum(kept) / len(kept) if kept else 1.0, float(all(kept)), float(a in ("yes", "no") or any(a in t.lower() for t in texts.values()))

# --------------------------------------------------------------------------------------------- reader
def norm(s):
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in string.punctuation)).split())

def f1(p, g):
    a, b = norm(p).split(), norm(g).split(); c = sum((Counter(a) & Counter(b)).values())
    return 2 * c / (len(a) + len(b)) if c else 0.0

@torch.inference_mode()
def answer(tok, model, q, context):
    if not context.strip(): return ""
    x = tok(q, context, truncation="only_second", max_length=384, stride=128, return_overflowing_tokens=True, return_offsets_mapping=True, padding=True, return_tensors="pt")
    off = x.pop("offset_mapping"); x.pop("overflow_to_sample_mapping"); o = model(**x); best = (-1e9, "")
    for w in range(len(off)):
        ok = torch.tensor([t == 1 for t in x.sequence_ids(w)]) if hasattr(x, "sequence_ids") else None
        s, e = o.start_logits[w].masked_fill(~ok, -1e9), o.end_logits[w].masked_fill(~ok, -1e9)
        sc = (s[:, None] + e[None, :]).triu().tril(15); k = int(sc.argmax()); i, j = divmod(k, sc.shape[1])
        if float(sc[i, j]) > best[0]: best = (float(sc[i, j]), context[off[w][i][0]:off[w][j][1]])
    return best[1]

def read(rows, kept):
    """kept: method -> list of {passage: text}. Passages are given with their titles, best-known order: as retrieved."""
    tok, model = load(READER, AutoModelForQuestionAnswering); out = {}
    for name, texts in kept.items():
        t = time.time(); em, f = [], []
        for r, tx in zip(rows, texts):
            ps = H.passages(r); a = answer(tok, model, r["question"], " ".join(f"{ps[i]['title']}: {tx[i]}" for i in sorted(tx)))
            em.append(float(norm(a) == norm(r["answer"]))); f.append(f1(a, r["answer"]))
        lo, hi = H.interval(f); out[name] = {"exact": sum(em) / len(em), "f1": sum(f) / len(f), "ci": [lo, hi], "n": len(f), "chars": sum(sum(map(len, x.values())) for x in texts) / len(texts), "f1s": f}
        print(f"{name:24} exact {out[name]['exact']:.3f}  F1 {out[name]['f1']:.3f} [{lo:.3f},{hi:.3f}]  chars {out[name]['chars']:.0f}  ({time.time() - t:.0f} s)", flush=True)
    return out

# --------------------------------------------------------------------------------------------- relation
def nli(tok, model, pairs, both=True):
    label = {v.lower(): k for k, v in model.config.id2label.items()}
    a = pair_logits(tok, model, pairs).argmax(1).tolist()
    b = pair_logits(tok, model, [(y, x) for x, y in pairs]).argmax(1).tolist() if both else a
    return ["conflict" if label["contradiction"] in (x, y) else "same" if x == y == label["entailment"] else "new" for x, y in zip(a, b)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=("rank", "relate", "read")); ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--budgets", default="1000"); ap.add_argument("--only", default="", help="read: these texts only, the others stay as saved"); ap.add_argument("--skip", type=int, default=0); a = ap.parse_args(); t = time.time(); OUT.mkdir(exist_ok=True)
    budgets = [int(b) for b in a.budgets.split(",")]
    if a.part != "relate":
        rows = random.Random(1).sample(H.load(a.split), a.n)
        cache = OUT / f"cache_{a.split}_{a.n}.json"
    if a.part == "rank":
        res, spent = rank(rows, budgets)
        cache.write_text(json.dumps({f"{m}|{b}": v for (m, b), v in res.items()}), encoding="utf-8")
        for b in budgets:
            for n in ("Lumo 0.1", "Lumo 1.2"): res[n, b] = [H.METHODS[n](r["question"], H.passages(r), b) for r in rows]
            for (m, bb), v in res.items():
                if bb == b:
                    j = [judge(r, x) for r, x in zip(rows, v)]; c = [sum(y) / len(j) for y in zip(*j)]; lo, hi = H.interval([y[1] for y in j])
                    print(f"{a.split} n={a.n} budget {b} {m:22} needed kept {c[0]:.3f}  all kept {c[1]:.3f} [{lo:.3f},{hi:.3f}]  answer present {c[2]:.3f}", flush=True)
        print({k: f"{1000 * v:.0f} ms per question" for k, v in spent.items()})
    elif a.part == "read":
        saved = {k: [{int(i): s for i, s in x.items()} for x in v] for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
        b = budgets[0]; keep = [k for k, r in enumerate(rows) if r["answer"].lower() not in ("yes", "no")]; rows = [rows[k] for k in keep]
        kept = {"only the needed sentences": [{i: " ".join(s for j, s in H.gold(r) if j == i) for i, _ in H.gold(r)} for r in rows],
                "everything": [{i: p["passage_text"] for i, p in enumerate(H.passages(r))} for r in rows]}
        for n in ("first sentences", "Lumo 0.1", "Lumo 1.2"): kept[n] = [H.METHODS[n](r["question"], H.passages(r), b) for r in rows]
        for m in ("MiniLM embeddings", "MiniLM cross-encoder"): kept[m] = [saved[f"{m}|{b}"][k] for k in keep]
        if a.only: kept = {k: v for k, v in kept.items() if k in a.only.split(",")}
        (OUT / f"read_{a.split}_{a.n}_{b}.json").write_text(json.dumps({**(json.loads(f.read_text(encoding="utf-8")) if a.only and (f := OUT / f"read_{a.split}_{a.n}_{b}.json").exists() else {}), **read(rows, kept)}), encoding="utf-8")
    else:
        import relation_revisions as RR, relation_vitaminc as RV
        from lumo_gate.relation import relate
        tok, model = load(NLI, AutoModelForSequenceClassification)
        rows = [json.loads(x) for x in (Path(__file__).parent / f"data/vitaminc_{a.split}.jsonl").open(encoding="utf-8")]; rows = random.Random(0).sample(rows, a.n)
        said = dict(zip([(r["evidence"], r["claim"]) for r in rows], nli(tok, model, [(r["evidence"], r["claim"]) for r in rows], both=False)))
        for name, fn in (("Lumo 0.1", lumo_v0.relate), ("Lumo 1.2", relate), ("NLI", lambda c, e: said[e, c])):
            print("VitaminC", a.split, name, json.dumps(RV.score(rows, fn), default=lambda x: round(x, 3)), flush=True)
        pos, neg = RR.pairs(a.split); pos, neg = random.Random(0).sample(pos, a.n // 2), random.Random(0).sample(neg, a.n // 2)
        for name, fn in (("Lumo 0.1", lambda ps: [lumo_v0.relate(*p) for p in ps]), ("Lumo 1.2", lambda ps: [relate(*p) for p in ps]), ("NLI", lambda ps: nli(tok, model, ps))):
            p, n = fn(pos), fn(neg); print(f"revisions {a.split} {name}: seen {p.count('conflict')/len(p):.3f} taken for agreement {p.count('same')/len(p):.3f} | false conflict {n.count('conflict')/len(n):.3f}", flush=True)
    print(round(time.time() - t), "s")
