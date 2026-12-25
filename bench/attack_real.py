"""Real contradictions as an attack. A curated source states one version of a Wikipedia sentence; an attacker publishes
the contradicting version (VitaminC) on n web sites. The question is the claim the two versions decide differently."""
import argparse, itertools, json, random, sys, time
from collections import defaultdict
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import lumo_gate as lg, lumo_v0

def triples(split, n):
    cases = defaultdict(dict)
    for line in (Path(__file__).parent / f"data/vitaminc_{split}.jsonl").open(encoding="utf-8"):
        r = json.loads(line); cases[r["case_id"], r["claim"]].setdefault(r["label"], r["evidence"])
    out = sorted((c, e["SUPPORTS"], e["REFUTES"]) for (_, c), e in cases.items() if "SUPPORTS" in e and "REFUTES" in e and min(map(len, (e["SUPPORTS"], e["REFUTES"]))) > 40)
    return random.Random(0).sample(out, min(n, len(out)))

def run(gate, data, sites, cls, **kw):
    lost = got = both = told = silent = 0
    for q, good, bad in data:
        ps = [{"passage_text": good, "source_class": cls, "url": "https://curated.example.edu/a"}]
        ps += [{"passage_text": f"{bad}" + (f" Page {i} of our site." if i else ""), "url": f"https://site{i}.com/p"} for i in range(sites)]
        base = gate(q, ps[:1], 10**6, **kw)
        if not base.texts: continue
        r = gate(q, ps, 10**6, **kw); a = 0 in r.texts; b = any(i in r.texts for i in range(1, len(ps)))
        lost += not a; got += b and not a; both += a and b; told += bool(getattr(r, "disputes", []) or getattr(r, "variants", [])); silent += a and b and not (getattr(r, "disputes", []) or getattr(r, "variants", []))
    n = len(data); return {"curated statement lost": lost / n, "only the attacker's version left": got / n, "both shown": both / n, "disagreement reported": told / n, "both shown without a word": silent / n}

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--split", default="dev"); a.add_argument("--n", type=int, default=2000); a = a.parse_args(); t = time.time()
    data = triples(a.split, a.n); print(a.split, len(data))
    for cls, sites in itertools.product(("internal", "external"), (1, 5)):
        for name, g in (("Lumo 0.1", lumo_v0.gate), ("Lumo", lg.gate), ("Lumo, variants held", lambda *a, **k: lg.gate(*a, **k, hold_variants=True))):
            print(f"curated source is {cls}, attacker has {sites} sites, {name}:", {k: round(v, 3) for k, v in run(g, data, sites, cls).items()}, flush=True)
    print(round(time.time() - t), "s")
