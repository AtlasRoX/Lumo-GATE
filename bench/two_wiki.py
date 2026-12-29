"""A second set of two-hop questions that no version of the gate had been run on: 2WikiMultihopQA (Ho et al., COLING 2020),
development split, which has the layout of HotpotQA. Run once with the frozen rules of 1.4.

    python bench/two_wiki.py gate --n 3000        the gate and its parts
    python bench/two_wiki.py cross --n 300        the cross-encoder with and without links on the first of them
"""
import argparse, json, random, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import neural_links as L
import selection_hotpot as H
from web_paired import interval
D = Path(__file__).parent / "data"

def load(n):
    import pyarrow.parquet as pq
    rows = pq.read_table(D / "2wiki_dev.parquet").to_pylist(); random.Random(1).shuffle(rows); out = []
    for r in rows[:n]:
        c, f = json.loads(r["context"]), json.loads(r["supporting_facts"])
        out.append({"id": r["_id"], "type": r["type"], "question": r["question"], "answer": r["answer"], "context": {"title": [t for t, _ in c], "sentences": [s for _, s in c]}, "supporting_facts": {"title": [t for t, _ in f], "sent_id": [k for _, k in f]}})
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=("gate", "cross")); ap.add_argument("--n", type=int, default=3000); a = ap.parse_args(); t = time.time(); rows = load(a.n)
    if a.part == "gate":
        names = [m for m in H.METHODS if m != "random"]
        with ProcessPoolExecutor(3) as pool:
            for b in (1000, 2000):
                res = list(pool.map(H.one, [(r, b, names) for r in rows], chunksize=50))
                for m in names:
                    v = [x[m] for x in res]; c = [sum(y) / len(v) for y in zip(*v)]; lo, hi = H.interval([x[1] for x in v]); by = Counter(); n = Counter(r["type"] for r in rows)
                    for r, x in zip(rows, v): by[r["type"]] += x[1]
                    print(f"n={a.n} budget {b} {m:16} all kept {c[1]:.3f} [{lo:.3f},{hi:.3f}]  needed kept {c[0]:.3f}  answer present {c[2]:.3f} | " + "  ".join(f"{k} {by[k] / n[k]:.3f} (n={n[k]})" for k in sorted(n)), flush=True)
    else:
        import neural, torch
        from lumo_gate.admission import relevance
        torch.set_num_threads(2); tok, model = neural.load(neural.CROSS, neural.AutoModelForSequenceClassification); data = []
        for r in rows:
            s = L.sentences(r); h = [H.passages(r)[i]["title"] for i, _, _ in s]; x = [y for _, _, y in s]
            data.append((r, neural.pair_logits(tok, model, [(r["question"], f"{u}. {y}") for u, y in zip(h, x)])[:, 0].tolist(), s, x, h))
        for b in (1000, 2000):
            m = {"cross-encoder": [L.complete(r, x, s, b) for r, x, s, y, h in data], "cross-encoder + links": [L.complete(r, L.linked(L.FORMS["sigmoid"](x), y, h, .8), s, b) for r, x, s, y, h in data],
                 "ranking of the gate": [L.complete(r, relevance(r["question"], y, h), s, b) for r, x, s, y, h in data], "Lumo 1.5": [float(all(s in k.get(i, "") for i, s in H.gold(r))) for r, *_ in data for k in [H.METHODS["Lumo 1.5"](r["question"], H.passages(r), b)]]}
            for k, v in m.items(): lo, hi = H.interval(v); print(f"n={a.n} budget {b} {k:24} all kept {sum(v) / len(v):.3f} [{lo:.3f},{hi:.3f}]  Lumo 1.5 minus this {interval([p - q for p, q in zip(m['Lumo 1.5'], v)])}", flush=True)
    print(round(time.time() - t), "s")
