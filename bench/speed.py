"""Seconds per HotpotQA question (ten paragraphs) for the gate and the neural rankers, measured in turn on the same
questions in one process. The gate runs on one core, the models on the threads that PyTorch chooses.

    python bench/speed.py --n 100
"""
import argparse, statistics, time
import neural
import torch
from neural import H, lumo_v0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); n = ap.parse_args().n
    et, em = neural.load(neural.EMBED, neural.AutoModel)
    ct, cm = neural.load(neural.CROSS, neural.AutoModelForSequenceClassification)
    spent = {k: [] for k in ("Lumo 0.1", "Lumo 1.0", "MiniLM embeddings", "MiniLM cross-encoder")}
    for r in H.load("test")[: n + 3]:
        ps, q = H.passages(r), r["question"]
        texts = [f"{p['title']}. {s}" for p in ps for s in lumo_v0.split_sentences(p["passage_text"])]
        for name, job in (("Lumo 0.1", lambda: H.METHODS["Lumo 0.1"](q, ps, 1000)),
                          ("Lumo 1.0", lambda: H.METHODS["Lumo 1.0"](q, ps, 1000)),
                          ("MiniLM embeddings", lambda: neural.embed(et, em, [q] + texts)),
                          ("MiniLM cross-encoder", lambda: neural.pair_logits(ct, cm, [(q, x) for x in texts]))):
            t = time.perf_counter(); job(); spent[name].append(1000 * (time.perf_counter() - t))
    print(n, "questions;", torch.get_num_threads(), "threads for the models")
    for k, v in spent.items():
        v = v[3:]  # the first questions warm the caches
        print(f"{k:22} median {statistics.median(v):6.0f} ms  mean {statistics.mean(v):6.0f} ms")
