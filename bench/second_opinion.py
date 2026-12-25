"""Pairs that the rules leave open, scored by small inference models: how many real contradictions could a second opinion
point out, and how often would it raise a false alarm? Contradictions: two versions of a Wikipedia sentence (VitaminC).
False alarms: sentences of different HotpotQA paragraphs that the gate would compare, and unlinked sentences of one
article (an upper bound, since some of these do contradict each other).

    python bench/second_opinion.py score --split dev --n 600 --model nli      writes data/opinion_dev_nli.json
    python bench/second_opinion.py table --split dev                          recall at fixed false alarm rates
"""
import argparse, itertools, json, os, random, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / "data" / "hf"))
sys.path[:0] = [str(HERE.parent), str(HERE)]
import relation_revisions as RR, selection_hotpot as H
from lumo_gate.relation import analyse, relate, variant
from lumo_gate.subject import same_subject
from lumo_gate.text import split_sentences

def different_pages(split, n):
    """Pairs of sentences of different paragraphs that the gate compares and leaves open."""
    out = set()
    for r in random.Random(2).sample(H.load(split), 400):
        s = [(p["title"], x) for p in H.passages(r) for x in split_sentences(p["passage_text"]) if len(x) >= 25]
        for (ta, a), (tb, b) in itertools.combinations(s, 2):
            x, y = analyse(a), analyse(b)
            if ta != tb and len((x.content | x.ids) & (y.content | y.ids)) >= 2 and same_subject(a, b, ta, tb) and relate(a, b) == "new": out.add((a, b))
    return random.Random(0).sample(sorted(out), min(n, len(out))), len(out)

def sets(split, n):
    pos, neg = RR.pairs(split); rng = random.Random(0)
    still = lambda ps: rng.sample([p for p in rng.sample(ps, min(len(ps), 4 * n)) if relate(*p) == "new"], n)
    return {"contradicting": still(pos), "unlinked": still(neg), "different pages": different_pages(split, n)[0]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=("score", "table")); ap.add_argument("--split", default="dev"); ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--model", default="nli"); a = ap.parse_args(); t = time.time()
    if a.part == "score":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import neural
        torch.set_num_threads(2); out = {}
        name = {"nli": neural.NLI, "vitaminc": "tals/albert-base-vitaminc-mnli"}[a.model]; rev = neural.REVISION.get(name, "5c9fea6e2ffa1fe7187fc3d29ffeba5d77b46da9")
        tok, model = (c.from_pretrained(name, revision=rev) for c in (AutoTokenizer, AutoModelForSequenceClassification)); model.eval(); print(model.config.id2label)
        for k, ps in sets(a.split, a.n).items():
            x, y = (torch.softmax(neural.pair_logits(tok, model, q), 1).tolist() for q in (ps, [(b, c) for c, b in ps]))
            out[k] = [{"a": p[0], "b": p[1], "ab": u, "ba": v} for p, u, v in zip(ps, x, y)]; print(k, len(ps), round(time.time() - t), "s", flush=True)
        out["labels"] = model.config.id2label; (HERE / f"data/opinion_{a.split}_{a.model}.json").write_text(json.dumps(out), encoding="utf-8")
    else:
        for f in sorted((HERE / "data").glob(f"opinion_{a.split}_*.json")):
            d = json.loads(f.read_text(encoding="utf-8")); lab = {v.lower(): int(k) for k, v in d.pop("labels").items()}
            c = next((v for k, v in lab.items() if k.startswith(("contra", "refute"))), None)
            for how, fn in (("mean", lambda r: (r["ab"][c] + r["ba"][c]) / 2), ("min", lambda r: min(r["ab"][c], r["ba"][c]))):
                s = {k: sorted((fn(r) for r in v), reverse=True) for k, v in d.items()}
                for rate in (0.005, 0.01, 0.02, 0.05):
                    th = s["different pages"][int(rate * len(s["different pages"]))]
                    print(f"{f.stem} {how:4} alarms {rate:.3f} on different pages: threshold {th:.4f} contradicting {sum(x > th for x in s['contradicting']) / len(s['contradicting']):.3f} unlinked {sum(x > th for x in s['unlinked']) / len(s['unlinked']):.3f}")
            print("variants by rule:", {k: round(sum(variant(r["a"], r["b"]) is not None for r in v) / len(v), 3) for k, v in d.items()})
