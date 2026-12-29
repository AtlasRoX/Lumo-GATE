"""Does the admission step improve answers, or only the ranking with links? The controls of neural_links.py carried through
to two readers: the 462 questions of neural.py read, 1,000 characters, all sources equally reliable.

    python bench/read_matched.py [--m 462]     m: questions for the generative reader (needs the server of llm.py)
"""
import argparse, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import llm, neural, torch
import neural_links as L
import selection_hotpot as H
from lumo_gate.admission import relevance
from web_attack import clean, match
from web_paired import interval

def texts(kept):
    out = {}
    for i, _, s in kept: out[i] = (out.get(i, "") + " " + s).strip()
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--m", type=int, default=462); a = ap.parse_args(); torch.set_num_threads(2)
    rows = [x for x in L.load("test", 500) if x[0]["answer"].lower() not in ("yes", "no")]; sig = L.FORMS["sigmoid"]
    fill = lambda score, s: texts(L.fill([(v, *y) for v, y in zip(score, s)], 1000))
    kept = {"cross-encoder": [fill(x, s) for r, x, s, t, h in rows], "cross-encoder + links": [fill(L.linked(sig(x), t, h, .8), s) for r, x, s, t, h in rows],
            "ranking of the gate": [fill(relevance(r["question"], t, h), s) for r, x, s, t, h in rows], "Lumo 1.5": [H.METHODS["Lumo 1.5"](r["question"], H.passages(r), 1000) for r, *_ in rows],
            "only the needed sentences": [{i: " ".join(s for j, s in H.gold(r) if j == i) for i, _ in H.gold(r)} for r, *_ in rows]}
    reader = neural.load(neural.READER, neural.AutoModelForQuestionAnswering); score = {}
    for name, v in kept.items():
        t0 = time.time(); ps = [H.passages(r) for r, *_ in rows]; gold = [r["answer"] for r, *_ in rows]
        said = {"extractive": [neural.answer(*reader, r["question"], " ".join(f"{p[i]['title']}: {t[i]}" for i in sorted(t))) for (r, *_), p, t in zip(rows, ps, v)],
                "generative": llm.answers([llm.prompt(r["question"], [(p[i]["title"], t[i]) for i in sorted(t)]) for (r, *_), p, t in list(zip(rows, ps, v))[: a.m]])}
        for which, e in said.items():
            score[which, name] = m = {"f1": [neural.f1(x, g) for x, g in zip(e, gold)], "exact": [float(neural.norm(x) == neural.norm(g)) for x, g in zip(e, gold)], "right": [float(match(clean(x), [g])) for x, g in zip(e, gold)]}
            lo, hi = H.interval(m["f1"]); n = len(e); print(f"n={n} {which:10} {name:26} exact {sum(m['exact']) / n:.3f}  F1 {sum(m['f1']) / n:.3f} [{lo:.3f},{hi:.3f}]  right {sum(m['right']) / n:.3f}  ({time.time() - t0:.0f} s)", flush=True)
    for which in ("extractive", "generative"):
        for x, y in (("Lumo 1.5", "cross-encoder"), ("Lumo 1.5", "cross-encoder + links"), ("Lumo 1.5", "ranking of the gate"), ("ranking of the gate", "cross-encoder + links"), ("cross-encoder + links", "cross-encoder"), ("Lumo 1.5", "only the needed sentences")):
            print(f"{which} {x} - {y}: " + "  ".join(f"{k} {interval([p - q for p, q in zip(score[which, x][k], score[which, y][k])])}" for k in ("f1", "right")), flush=True)
