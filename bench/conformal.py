"""Does calibrate() keep its promise? The threshold comes from the development questions of HotpotQA, the check from the
test questions. kept: share of questions of which every needed sentence passes the threshold; left: share of the text."""
import argparse, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_gate as lg
import selection_hotpot as H

def example(r):
    need = H.gold(r)
    return r["question"], H.passages(r), lambda i, s: any(i == j and (s in g or g in s) for j, g in need)

def check(args):
    r, thresholds = args
    q, ps, needed = example(r); out = []
    everything = [(i, s) for i, p in enumerate(ps) for s in lg.split_sentences(p["passage_text"])]
    for t in thresholds:
        have = {(f.doc, f.text) for f in lg.gate(q, ps, 10**6, min_relevance=t, per_passage=10**6).facts}
        out.append((all(x in have for x in everything if needed(*x)), sum(len(s) for _, s in have) / sum(len(s) for _, s in everything)))
    return out

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--n", type=int, default=2000); a.add_argument("--calibration", type=int, default=1000); a = a.parse_args(); t0 = time.time()
    cal = [example(r) for r in random.Random(0).sample(H.load("dev"), a.calibration)]; found = {}
    for m in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
        try: found[m] = lg.calibrate(cal, m)
        except ValueError as e: print(f"miss rate {m}: refused, {e}", flush=True)
    rows = random.Random(1).sample(H.load("test"), a.n)
    with ProcessPoolExecutor(3) as pool: res = list(pool.map(check, [(r, list(found.values())) for r in rows], chunksize=25))
    for k, (m, th) in enumerate(found.items()):
        kept = [float(x[k][0]) for x in res]; lo, hi = H.interval(kept)
        print(f"promised {1 - m:.2f}  threshold {th:.3f}  kept {sum(kept) / len(kept):.3f} [{lo:.3f},{hi:.3f}]  text left {sum(x[k][1] for x in res) / len(res):.3f}", flush=True)
    print(round(time.time() - t0), "s")
