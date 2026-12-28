"""Quantities in text written by others: EQUATE (Ravichander et al., CoNLL 2019), five sets of sentence pairs. Never used
in development; run once with the frozen rules. The gate's "same" is stricter than entailment ("more than 5" follows from
"7"), so the question is how often a claim is wrong: "conflict" on a pair that is no contradiction, "same" on one that is
neither entailed. python bench/equate.py [--nli]"""
import json, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_v0
from lumo_gate.relation import relate
SETS = ("RTE_Quant", "NewsNLI", "RedditNLI", "StressTest", "AWPNLI")

def rows():
    for name in SETS:
        for line in (Path(__file__).parent / f"data/equate/{name}.jsonl").open(encoding="utf-8"):
            r = json.loads(line); yield name, r["gold_label"], r["sentence1"], r["sentence2"]

def show(name, data, said):
    by = defaultdict(Counter)
    for (part, gold, _, _), s in zip(data, said): by[part][gold, s] += 1
    by["all"] = sum(by.values(), Counter())
    for part, c in by.items():
        conf, same = sum(v for (g, s), v in c.items() if s == "conflict"), sum(v for (g, s), v in c.items() if s == "same")
        contra = sum(v for (g, s), v in c.items() if g == "contradiction"); n = sum(c.values())
        print(f"{name:9} {part:10} n={n:5} conflict said {conf:5} right {c['contradiction', 'conflict']:5} (of {contra:4}) | same said {same:5} right {c['entailment', 'same']:5} contradiction {c['contradiction', 'same']:4}", flush=True)

if __name__ == "__main__":
    t = time.time(); data = list(rows())
    show("Lumo 0.1", data, [lumo_v0.relate(a, b) for *_, a, b in data]); show("Lumo 1.4", data, [relate(a, b) for *_, a, b in data])
    if "--nli" in sys.argv:
        import neural
        from transformers import AutoModelForSequenceClassification
        data = random.Random(0).sample(data, 1500); model = neural.load(neural.NLI, AutoModelForSequenceClassification)
        show("NLI 1500", data, neural.nli(*model, [(a, b) for *_, a, b in data], both=False)); show("1.0 1500", data, [relate(a, b) for *_, a, b in data])
    print(round(time.time() - t), "s")
