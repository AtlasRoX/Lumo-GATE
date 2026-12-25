"""Contradictions claimed where there are none. The ten paragraphs of a HotpotQA question are about ten different things
and all come from Wikipedia, so almost no two sentences of different paragraphs contradict each other. Every sentence of
a question is compared with those of the other paragraphs, as the gate does.

    python bench/false_alarm.py --split test --n 2000 [--package PATH of another version of lumo_gate] [--no-titles: without the subject rule]
"""
import argparse, sys, time
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev"); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--package", default=str(Path(__file__).resolve().parents[1])); ap.add_argument("--no-titles", action="store_true"); a = ap.parse_args(); t = time.time()
    sys.path[:0] = [a.package, str(Path(__file__).resolve().parent)]
    import inspect, random
    import lumo_gate
    from lumo_gate.admission import Fact, _links
    from lumo_gate.text import split_sentences
    import selection_hotpot as H
    new = "titles" in inspect.signature(_links).parameters
    rows = H.load(a.split)[: a.n]; conflict, same, near, hit, sentences = set(), set(), set(), 0, 0
    for r in rows:
        ps = H.passages(r)
        f = [Fact(i, i, s, k, 1.0, "internal") for i, p in enumerate(ps) for k, s in enumerate(split_sentences(p["passage_text"])) if len(s) >= 25]
        n = []; sentences += len(f)
        x, y = _links(f, None, 0.7, 0.8, n, None if a.no_titles else [p["title"] for p in ps]) if new else _links(f, None, 0.7, 0.8)
        same |= {(f[i].text, f[j].text) for i, j in x}; conflict |= {(f[i].text, f[j].text) for i, j in y}; near |= {(f[i].text, f[j].text) for i, j, *_ in n}
        needed = {s for _, s in H.gold(r)}; hit += any(f[k].text in needed for p in y for k in p)
    print(f"Lumo {lumo_gate.__version__}{' without the subject rule' if a.no_titles else ''} {a.split} {len(rows)} questions, {sentences} sentences: contradictions claimed {len(conflict)}, "
          f"questions where one hits a needed sentence {hit}, agreements {len(same)}, almost equal {len(near)}  ({time.time() - t:.0f} s)")
    for x in random.Random(0).sample(sorted(conflict), min(a.show, len(conflict))): print("  ", x[0][:160], "||", x[1][:160])
