"""Selection on scientific abstracts (SciFact, Wadden et al., EMNLP 2020). Nothing was tuned on it.
Each claim comes with the abstracts it cites and the most similar other ones, 10 in all; needed: the rationale sentences."""
import json, sys
from collections import Counter
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import selection_hotpot as H
from lumo_gate.admission import bm25, terms
D = Path(__file__).parent / "data/scifact/data"

def questions():
    corpus = {str(d["doc_id"]): d for d in map(json.loads, (D / "corpus.jsonl").read_text(encoding="utf-8").splitlines())}
    ids = list(corpus); docs = [terms(corpus[i]["title"] + " " + " ".join(corpus[i]["abstract"])) for i in ids]
    index = {}
    for n, d in enumerate(docs):
        for t in set(d): index.setdefault(t, []).append(n)
    out = []
    for f in ("claims_train.jsonl", "claims_dev.jsonl"):
        for c in map(json.loads, (D / f).read_text(encoding="utf-8").splitlines()):
            if not c["evidence"]: continue
            q = terms(c["claim"]); hits = Counter()
            for t in dict.fromkeys(q):  # not a set: its order, and with it the order of equal hits, changes with every process
                if len(index.get(t, ())) < 1500: hits.update(index.get(t, ()))
            near = [n for n, _ in hits.most_common(80)]; s = bm25(q, [docs[n] for n in near])
            others = [ids[n] for _, n in sorted(zip(s, near), reverse=True) if ids[n] not in c["evidence"]]
            chosen = sorted((list(c["evidence"]) + others)[:10])
            need = sorted({(chosen.index(d), corpus[d]["abstract"][k].strip()) for d, sets in c["evidence"].items() for e in sets for k in e["sentences"]})
            ps = [{"title": corpus[d]["title"], "passage_text": " ".join(x.strip() for x in corpus[d]["abstract"]), "source_class": "internal", "doi": f"10.1/{d}"} for d in chosen]
            out.append((c["claim"], ps, need))
    return out

if __name__ == "__main__":
    qs = questions(); print(len(qs), "claims, mean characters", sum(len(p["passage_text"]) for _, ps, _ in qs for p in ps) // len(qs))
    for b in (2000, 4000):
        for n in ("random", "first sentences", "Lumo 0.1", "stems only", "stems + titles", "Lumo 1.5"):
            v = []
            for q, ps, need in qs:
                t = H.METHODS[n](q, ps, b); k = [s in t.get(i, "") for i, s in need]; v.append((sum(k) / len(k), float(all(k)), float(any(k))))
            lo, hi = H.interval([x[0] for x in v]); m = [sum(c) / len(v) for c in zip(*v)]
            print(f"budget {b} {n:16} needed kept {m[0]:.3f} [{lo:.3f},{hi:.3f}]  all kept {m[1]:.3f}  at least one {m[2]:.3f}", flush=True)
