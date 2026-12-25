"""The promise of calibrate() is an average over calibration sets. 500 random sets of 1,000 development questions against
all sampled test questions, and the same with the two groups mixed (then the promise must hold up to chance)."""
import random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import conformal, selection_hotpot as H
from lumo_gate.admission import MIN_SENTENCE_CHARS, relevance
from lumo_gate.text import split_sentences

def lowest(r):
    q, ps, needed = conformal.example(r)
    every = [(i, s) for i, p in enumerate(ps) for s in split_sentences(p["passage_text"])]; raw = [x for x in every if len(x[1]) >= MIN_SENTENCE_CHARS]
    sc = relevance(q, [s for _, s in raw], [ps[i]["title"] for i, _ in raw]); best = max(sc, default=0) or 1
    m = [v / best for x, v in zip(raw, sc) if needed(*x)] + [0.0 for x in every if len(x[1]) < MIN_SENTENCE_CHARS and needed(*x)]
    return min(m) if m else None

if __name__ == "__main__":
    t = time.time(); dev, test = H.load("dev"), random.Random(1).sample(H.load("test"), 2000)
    with ProcessPoolExecutor(2) as pool: a, b = ([x for x in pool.map(lowest, rows, chunksize=50) if x is not None] for rows in (dev, test))
    def average(cal, new, mix):
        rng, out = random.Random(0), {}
        for _ in range(500):
            pool_ = cal + new if mix else cal; rng.shuffle(pool_); c = sorted(pool_[:1000]); rest = pool_[1000:] if mix else new
            for al in (.1, .15, .2, .3, .4):
                th = c[int(al * 1001) - 1]; out.setdefault(al, []).append(sum(x >= th for x in rest) / len(rest))
        return {1 - k: (round(sum(v) / 500, 3), round(sorted(v)[12], 3), round(sorted(v)[487], 3)) for k, v in out.items()}
    print("development to test:", average(a[:], b, False)); print("mixed:", average(a[:], b, True)); print(round(time.time() - t), "s")
