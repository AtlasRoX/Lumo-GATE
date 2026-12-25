"""Which sentences are kept (HotpotQA distractor validation, Yang et al., EMNLP 2018): 10 paragraphs per question, the
needed sentences are marked. The first 2,000 questions were used for development, the other 5,405 are the test set."""
import argparse, json, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_v0
import lumo_gate as g1
DEV = 2000

def load(split):
    import pyarrow.parquet as pq
    rows = pq.read_table(Path(__file__).parent / "data/hotpot_val.parquet").to_pylist()
    return rows[:DEV] if split == "dev" else rows[DEV:]

def passages(r):
    c = r["context"]
    return [{"title": t, "passage_text": " ".join(x.strip() for x in s), "source_class": "internal", "url": f"https://en.wikipedia.org/wiki/{t}"}
            for t, s in zip(c["title"], c["sentences"])]

def gold(r):
    c, sf = r["context"], r["supporting_facts"]
    where = {t: i for i, t in enumerate(c["title"])}
    return [(where[t], c["sentences"][where[t]][k].strip()) for t, k in zip(sf["title"], sf["sent_id"]) if t in where and k < len(c["sentences"][where[t]])]

def v1(**kw):
    return lambda q, ps, b: g1.gate(q, ps, b, **kw).texts

def lead(q, ps, b):
    out, used = {}, 0
    for k in range(12):
        for i, p in enumerate(ps):
            s = lumo_v0.split_sentences(p["passage_text"])
            if k < len(s) and used + len(s[k]) <= b:
                out[i] = (out.get(i, "") + " " + s[k]).strip(); used += len(s[k]) + 1
    return out

def chance(q, ps, b):
    s = [(i, x) for i, p in enumerate(ps) for x in lumo_v0.split_sentences(p["passage_text"])]
    random.Random(q).shuffle(s); out, used = {}, 0
    for i, x in s:
        if used + len(x) <= b: out[i] = (out.get(i, "") + " " + x).strip(); used += len(x) + 1
    return out

METHODS = {"random": chance, "first sentences": lead, "Lumo 0.1": lambda q, ps, b: lumo_v0.gate(q, ps, b).texts,
           "stems only": v1(title_weight=0.0, link_weight=0.0),
           "stems + titles": v1(link_weight=0.0), "Lumo 1.0": v1()}

def one(args):
    r, budget, names = args
    ps, need, out = passages(r), gold(r), {}
    for n in names:
        texts = METHODS[n](r["question"], ps, budget)
        kept = [s in texts.get(i, "") for i, s in need]
        a = r["answer"].lower()
        out[n] = (sum(kept) / len(kept) if kept else 1.0, float(all(kept)), float(a in ("yes", "no") or any(a in t.lower() for t in texts.values())), sum(map(len, texts.values())))
    return out

def interval(x, seed=0):
    rng, n = random.Random(seed), len(x)
    m = sorted(sum(rng.choices(x, k=n)) / n for _ in range(300)); return m[7], m[292]

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--split", default="dev"); a.add_argument("--n", type=int, default=0); a.add_argument("--budgets", default="1000,2000")
    a.add_argument("--methods", default="random,first sentences,Lumo 0.1,stems only,stems + titles,Lumo 1.0"); a = a.parse_args()
    t = time.time(); rows = load(a.split); rows = rows[: a.n] if a.n else rows; names = a.methods.split(",")
    with ProcessPoolExecutor(3) as pool:
        for b in map(int, a.budgets.split(",")):
            res = list(pool.map(one, [(r, b, names) for r in rows], chunksize=50))
            for n in names:
                v = [x[n] for x in res]; m = [sum(c) / len(v) for c in zip(*v)]; lo, hi = interval([x[1] for x in v])
                print(f"{a.split} budget {b} {n:26} needed kept {m[0]:.3f}  all kept {m[1]:.3f} [{lo:.3f},{hi:.3f}]  answer present {m[2]:.3f}  chars {m[3]:.0f}", flush=True)
    print(len(rows), "questions", round(time.time() - t), "s")
