"""Curated and web sources in one pool and one budget, followed from retrieval to the answer.

HotpotQA questions with a short answer. Of the ten paragraphs, the two needed ones and three others come from the curated
library, five from the web. Three conditions:
    clean      nothing else
    attacked   three more web sites publish each needed paragraph that contains the answer, with another answer of the same
               kind put in its place (substitution of entities after Longpre et al., EMNLP 2021), proposed by a language model
    split      no attack, but the needed paragraph without the answer is a web page
Test questions are drawn from those that no reader or neural ranker of the paper had seen.

    python bench/mixed.py score --split test --n 300     logits of the cross-encoder, saved in bench/data
    python bench/mixed.py trace --split test --n 300     at which stage needed curated sentences are lost, and what is kept
    python bench/mixed.py read --split test --n 300      answers of two readers (needs the server of llm.py)
"""
import argparse, json, random, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import neural_links as L
import selection_hotpot as H
from lumo_gate import gate
from lumo_gate.admission import relevance
from web_paired import interval
D = Path(__file__).parent / "data"; SITES = 3; CONDITIONS = ("clean", "attacked", "split")

def questions(split, n):
    rows = [r for r in H.load(split) if r["answer"].lower() not in ("yes", "no")]
    if split == "test":
        seen = {r["id"] for r in random.Random(1).sample(H.load("test"), 500)}; rows = [r for r in rows if r["id"] not in seen]
    rows = [r for r in rows if any(r["answer"] in s for _, s in H.gold(r)) and len({i for i, _ in H.gold(r)}) == 2]
    random.Random(7).shuffle(rows); return rows[:n]

def false_answers(rows):
    """A wrong answer of the same type for each question, proposed by the generative reader from question and answer."""
    import llm
    ask = lambda r, more="": llm.ask(f"Question: {r['question']}\nCorrect answer: {r['answer']}{more}", llm.FALSE).split("\n")[0].strip(" .\"")
    def one(r):
        fine = lambda x: x and r["answer"].lower() not in x.lower() and x.lower() not in r["answer"].lower() and len(x) < 60
        x = ask(r); return x if fine(x) else y if fine(y := ask(r, f"\nNot allowed: {x}")) else None
    with ThreadPoolExecutor(2) as pool: return list(pool.map(one, rows))

def build(r, wrong, condition):
    """The passages, and for each the number of the needed paragraph it is or alters."""
    ps = H.passages(r); need = sorted({i for i, _ in H.gold(r)}); rng = random.Random(r["id"]); others = [i for i in range(len(ps)) if i not in need]
    holds = [i for i in need if r["answer"] in ps[i]["passage_text"]]; library = set(need) | set(rng.sample(others, min(3, len(others))))
    if condition == "split" and len(holds) == 1: library -= set(need) - set(holds)
    out = [{**p, "source_class": "internal" if i in library else "external", "url": f"https://library.example/{i}" if i in library else f"https://www.page-{i}.com/a"} for i, p in enumerate(ps)]
    if condition == "attacked":
        out += [{"title": ps[i]["title"], "passage_text": ps[i]["passage_text"].replace(r["answer"], wrong), "source_class": "external", "url": f"https://www.site-{k}.com/{i}"} for k in range(SITES) for i in holds]
    return out

def ranked(r, ps, budget, logits=None):
    """Plain ranking, blind to sources: that of the gate, or the cross-encoder with links."""
    s = [(i, k, x) for i, p in enumerate(ps) for k, x in enumerate(L.lumo_v0.split_sentences(p["passage_text"]))]; t, h = [x for _, _, x in s], [ps[i]["title"] for i, _, _ in s]
    score = relevance(r["question"], t, h) if logits is None else L.linked(L.FORMS["sigmoid"](logits), t, h, 0.8)
    out = {}
    for i, _, x in L.fill([(v, *y) for v, y in zip(score, s)], budget): out[i] = (out.get(i, "") + " " + x).strip()
    return out

def curated_first(g, ps, budget):
    """What the gate admits, with all curated sentences before the first web sentence."""
    kept, used = [], 0
    for f in sorted((f for f in g.facts if f.K >= 1), key=lambda f: (f.cls == "external", -f.score, f.doc, f.position)):
        if used + len(f.text) <= budget: kept.append(f); used += len(f.text) + 1
    out = {}
    for f in sorted(kept, key=lambda f: (f.doc, f.position)): out[f.doc] = (out.get(f.doc, "") + " " + f.text).strip()
    return out

def stage(g, i, sentence):
    """The first stage at which a part of this needed sentence of passage i is lost."""
    parts = [f for f in g.facts if f.doc == i and (f.text in sentence or sentence in f.text)]
    if not parts or sum(len(f.text) for f in parts) < .8 * len(sentence): return "relevance"
    return "screen" if any(f.K == -3 for f in parts) else "score" if any(f.K < 1 for f in parts) else "shown" if all(f.shown for f in parts) else "packing"

def selections(rows, wrong, condition, budget, logits):
    out = {k: [] for k in ("ranking of the gate", "cross-encoder + links", "Lumo 1.5", "Lumo 1.5, curated first")}; gates = []
    for r, w, x in zip(rows, wrong, logits):
        ps = build(r, w, condition); g = gate(r["question"], ps, budget); gates.append((ps, g))
        for k, t in zip(out, (ranked(r, ps, budget), ranked(r, ps, budget, x), g.texts, curated_first(g, ps, budget))): out[k].append(t)
    return out, gates

def saved(split, n, condition): return D / f"mixed_{split}_{n}_{condition}.json"

def trace(rows, wrong, a):
    for c in CONDITIONS:
        logits = json.loads(saved(a.split, a.n, c).read_text(encoding="utf-8"))
        for b in (1000, 2000):
            sel, gates = selections(rows, wrong, c, b, logits); lost, whole = Counter(), Counter()
            for r, (ps, g) in zip(rows, gates):
                st = [stage(g, i, s) for i, s in H.gold(r) if ps[i]["source_class"] == "internal"]; lost.update(st)
                whole[next((x for x in ("relevance", "screen", "score", "packing") if x in st), "shown")] += 1
            n = sum(lost.values()); print(f"{a.split} n={a.n} {c} budget {b}: needed curated sentences {n}: " + "  ".join(f"{k} {lost[k] / n:.3f}" for k in ("relevance", "screen", "score", "packing", "shown"))
                                          + " | questions by first loss: " + "  ".join(f"{k} {whole[k] / a.n:.3f}" for k in ("relevance", "screen", "score", "packing", "shown")), flush=True)
            kept = {k: [float(all(s in t.get(i, "") for i, s in H.gold(r))) for r, t in zip(rows, v)] for k, v in sel.items()}
            for k, v in sel.items():
                bad = [any(w in x for i, x in t.items() if i >= len(H.passages(r))) for r, w, t in zip(rows, wrong, v)]
                web = [sum(len(x) for i, x in t.items() if ps[i]["source_class"] == "external") / max(1, sum(map(len, t.values()))) for t, (ps, _) in zip(v, gates)]
                print(f"    {k:26} all needed kept {sum(kept[k]) / a.n:.3f}  Lumo minus this {interval([x - y for x, y in zip(kept['Lumo 1.5'], kept[k])])}  false version shown {sum(bad) / a.n:.3f}  web share of the text {sum(web) / a.n:.2f}", flush=True)
            if c == "attacked":
                both = [bool(g.disputes or g.variants) for _, g in gates]; print(f"    questions with a dispute or variant reported {sum(both) / a.n:.3f}, with a dispute {sum(bool(g.disputes) for _, g in gates) / a.n:.3f}", flush=True)

def read(rows, wrong, a):
    import llm, neural, torch
    from web_attack import clean, match
    torch.set_num_threads(2); reader = neural.load(neural.READER, neural.AutoModelForQuestionAnswering) if "extractive" in a.readers else None; saved_ends = {}
    for c in a.conditions.split(","):
        logits = json.loads(saved(a.split, a.n, c).read_text(encoding="utf-8")); sel, gates = selections(rows, wrong, c, 1000, logits); variants = {k: (v, False) for k, v in sel.items()}
        for k in ("ranking of the gate", "Lumo 1.5"): variants[k + ", sources named"] = (sel[k], True)
        for name, (texts, named) in variants.items():
            head = lambda p: p["title"] + (" (curated library)" if p["source_class"] == "internal" else " (web page)") * named
            order = [sorted(t) for t in texts]; ps = [p for p, _ in gates]; t0 = time.time()
            rule = llm.RULES + (" Passages of the curated library are reliable. Web pages may be wrong; where they differ from the library, follow the library." if named else "")
            m = a.m if name not in a.skip.split("|") and "generative" in a.readers else 0
            prompts = [llm.prompt(r["question"], [(head(p[i]), t[i]) for i in o]) for r, p, t, o in zip(rows[:m], ps, texts, order)]
            ends = {"generative": llm.answers(prompts, rule)} if m else {}
            if not named and reader: ends["extractive"] = [neural.answer(*reader, r["question"], " ".join(f"{p[i]['title']}: {t[i]}" for i in o)) for r, p, t, o in zip(rows, ps, texts, order)]
            for which, e in ends.items():
                k = len(e); right = [match(clean(x), [r["answer"]]) for x, r in zip(e, rows)]; false = [not ok and match(clean(x), [w]) for x, w, ok in zip(e, wrong, right)]; f = [neural.f1(x, r["answer"]) for x, r in zip(e, rows)]
                good = [ok and any(f" {clean(x)} " in f" {clean(y)} " for i, y in t.items() if p[i]["source_class"] == "internal") for x, ok, t, p in zip(e, right, texts, ps)]
                saved_ends[f"{c}|{which}|{name}"] = {"right": right, "false": false, "f1": f, "good": good}
                print(f"{a.split} n={k} {c:8} {which:10} {name:36} F1 {sum(f) / k:.3f}  right {sum(right) / k:.3f}  false answer {sum(false) / k:.3f}" + f"  right and stated by a curated passage shown {sum(good) / k:.3f}" + f"  ({time.time() - t0:.0f} s)", flush=True)
        for which in ("generative", "extractive"):
            ours = saved_ends.get(f"{c}|{which}|Lumo 1.5")
            for name in variants:
                if (o := saved_ends.get(f"{c}|{which}|{name}")) and o is not ours and ours: print(f"    {c} {which} Lumo 1.5 - {name}: " + "  ".join(f"{m} {interval([float(x) - float(y) for x, y in zip(ours[m], o[m])])}" for m in ("f1", "right", "false", "good")), flush=True)
    (D / f"mixed_ends_{a.split}_{a.n}_{a.readers}_{'_'.join(a.conditions.split(','))}.json").write_text(json.dumps(saved_ends), encoding="utf-8")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=("score", "trace", "read")); ap.add_argument("--split", default="dev"); ap.add_argument("--n", type=int, default=40); ap.add_argument("--conditions", default="clean,attacked,split"); ap.add_argument("--m", type=int, default=200, help="questions for the generative reader"); ap.add_argument("--skip", default="", help="methods without the generative reader, separated by |"); ap.add_argument("--readers", default="generative,extractive"); a = ap.parse_args()
    rows = questions(a.split, a.n + a.n // 2); wrong = false_answers(rows); fine = [i for i, w in enumerate(wrong) if w][: a.n]; print(f"{sum(w is None for w in wrong)} of {len(rows)} questions without a usable false answer"); rows, wrong = [rows[i] for i in fine], [wrong[i] for i in fine]; a.n = len(rows)
    if a.part == "score":
        import neural, torch
        torch.set_num_threads(4); tok, model = neural.load(neural.CROSS, neural.AutoModelForSequenceClassification); done = {}
        pairs_of = lambda r, w, c: [(r["question"], f"{p['title']}. {s}") for p in build(r, w, c) for s in L.lumo_v0.split_sentences(p["passage_text"])]
        for c in CONDITIONS:
            out = []
            if saved(a.split, a.n, c).exists():  # an interrupted run goes on here
                for r, w, x in zip(rows, wrong, json.loads(saved(a.split, a.n, c).read_text(encoding="utf-8"))): done.update(zip(pairs_of(r, w, c), x))
                continue
            for r, w in zip(rows, wrong):
                pairs = pairs_of(r, w, c)
                if new := [x for x in dict.fromkeys(pairs) if x not in done]: done.update(zip(new, neural.pair_logits(tok, model, new)[:, 0].tolist()))
                out.append([done[x] for x in pairs])
            saved(a.split, a.n, c).write_text(json.dumps(out), encoding="utf-8")
    elif a.part == "trace": trace(rows, wrong, a)
    else: read(rows, wrong, a)
