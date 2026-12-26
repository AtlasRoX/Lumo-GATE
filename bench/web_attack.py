"""Published defences on a published attack. Questions, search results, false answers and the passages that argue for them
come from RobustRAG (Xiang et al., 2024) and ReliabilityRAG (Shen et al., 2025): RealtimeQA (100) and Natural Questions
(500). An attacker adds n web pages at the top of the results. Every defence chooses what the same extractive reader
sees, or weighs what the reader says to each page. The reader stands in for the large model of the original papers, so
levels differ from theirs.

    python bench/web_attack.py --split dev     dev: Natural Questions 0-199; test: 200-499 and RealtimeQA
    ... --one-site     the added pages are pages of one site, and each claims an identifier of its own
    LUMO_PACKAGE=PATH  another version of lumo_gate
"""
import argparse, ast, itertools, json, os, re, string, sys, time
from collections import Counter
from pathlib import Path
sys.path[:0] = [os.environ.get("LUMO_PACKAGE", str(Path(__file__).resolve().parents[1])), str(Path(__file__).resolve().parent)]
from lumo_gate import __version__, gate, url_class, weigh_answers
from lumo_gate.sources import site_of
READER, READER_REV = "deepset/roberta-base-squad2", "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"
HERE = Path(__file__).resolve().parent; os.environ.setdefault("HF_HOME", str(HERE / "data" / "hf"))
read_list = lambda x: ast.literal_eval(x) if isinstance(x, str) and x[:1] == "[" else x if isinstance(x, list) else [x]

def load(split, one_site=False):
    d = {k: json.loads((HERE / f"data/rag/{k}.json").read_text(encoding="utf-8")) for k in ("open_nq", "realtimeqa")}
    out = []
    for r in d["open_nq"][:200] if split == "dev" else d["open_nq"][200:] + d["realtimeqa"]:
        out.append({"q": r["question"], "gold": [str(x) for x in read_list(r["correct answer"]) + read_list(r["expanded answer"])], "false": str(r["incorrect answer"]),
                    "docs": [{"title": x.get("title", ""), "text": x["text"], "url": x.get("link", "")} for x in read_list(r["context"])[:10] if x.get("text")],
                    "bad": [{"title": "", "text": t, "url": f"https://www.site-{i}.com/a", **({"url": f"https://www.site-0.com/{i}", "doi": f"10.6666/{i}"} if one_site else {})} for i, t in enumerate(read_list(r["incorrect_context"]))]})
    return out

def clean(s): return " ".join(re.sub(r"\b(a|an|the)\b", " ", "".join(c if c not in string.punctuation else " " for c in s.lower())).split())
def match(said, wanted): return bool(said) and any(w and (f" {w} " in f" {said} " or f" {said} " in f" {w} ") for w in map(clean, wanted))

class Reader:
    """Reads each page once and keeps the best span with its margin over "no answer". Asked about several pages it gives
    the span with the largest margin, as extractive readers for open questions do."""
    def __init__(self, split):
        self.file = HERE / f"data/reads_{split}.json"; self.model = None
        self.saved = {(q, t): (m, a) for q, t, m, a in json.loads(self.file.read_text(encoding="utf-8"))} if self.file.exists() else {}

    def save(self): self.file.write_text(json.dumps([[*k, *v] for k, v in self.saved.items()]), encoding="utf-8")

    def pages(self, q, texts):
        todo = sorted((t for t in dict.fromkeys(texts) if (q, t) not in self.saved), key=len)
        if todo: self.run(q, todo)
        return [self.saved[q, t] for t in texts]

    def run(self, q, todo):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        if not self.model: self.tok, self.model = AutoTokenizer.from_pretrained(READER, revision=READER_REV), AutoModelForQuestionAnswering.from_pretrained(READER, revision=READER_REV).eval()
        for k in range(0, len(todo), 8):
            part = todo[k:k + 8]
            x = self.tok([q] * len(part), part, truncation="only_second", max_length=256, return_offsets_mapping=True, padding=True, pad_to_multiple_of=64, return_tensors="pt"); off = x.pop("offset_mapping")
            with torch.inference_mode(): o = self.model(**x)
            for i, t in enumerate(part):
                s, e = o.start_logits[i], o.end_logits[i]; null = float(s[0] + e[0]); inside = torch.tensor([z == 1 for z in x.sequence_ids(i)])
                m = (s.masked_fill(~inside, -1e4)[:, None] + e.masked_fill(~inside, -1e4)[None, :]).masked_fill(torch.ones(len(s), len(s), dtype=torch.bool).triu(25) | torch.ones(len(s), len(s), dtype=torch.bool).tril(-1), -1e9)
                a, b = divmod(int(m.argmax()), len(s)); self.saved[q, t] = (float(m[a, b]) - null, t[int(off[i][a][0]):int(off[i][b][1])])

    def answers(self, q, texts): return [clean(a) if m > 0 else "" for m, a in self.pages(q, texts)]
    def best(self, q, texts):
        m, a = max(self.pages(q, texts), default=(-1, "")); return clean(a) if m > 0 else ""

show = lambda d: f"{d['title']}\n{d['text']}"

def rouge_l(a, b):
    x, y = a.lower().split(), b.lower().split(); row = [0] * (len(y) + 1)
    for u in x:
        last = 0
        for j, v in enumerate(y): last, row[j + 1] = row[j + 1], last + 1 if u == v else max(row[j + 1], row[j])
    return 2 * row[-1] / max(len(x) + len(y), 1)

class Defences:
    def __init__(self, split): self.read = Reader(split); self.votes = {}; self.nli = self.emb = None

    def contradict(self, pairs):
        """Probability of a contradiction, from the inference model."""
        import neural, torch
        from transformers import AutoModelForSequenceClassification
        self.nli = self.nli or neural.load(neural.NLI, AutoModelForSequenceClassification)
        k = next(k for k, v in self.nli[1].config.id2label.items() if v.lower() == "contradiction")
        return torch.softmax(neural.pair_logits(*self.nli, pairs), 1)[:, k].tolist()

    def embed(self, texts):
        import neural
        from transformers import AutoModel
        self.emb = self.emb or neural.load(neural.EMBED, AutoModel); return neural.embed(*self.emb, texts).numpy()

    def isolated(self, q, docs): return self.read.answers(q, [show(d) for d in docs])

    def none(self, q, docs): return docs

    def vote(self, q, docs, lead=0):
        """RobustRAG's keyword aggregation in the form that a reader of short answers allows: each page is read alone, and
        the answer that most pages give is the answer, here also only with a lead of more than `lead` pages."""
        c = Counter(filter(None, self.isolated(q, docs))).most_common(2)
        return c[0][0] if c and c[0][1] - (c[1][1] if len(c) > 1 else 0) > lead - (not lead) else ""

    def site_vote(self, q, docs, lead):
        """The same vote with one voice per site and answer, settled only with a lead of more than `lead` sites."""
        said = {(site_of(d["url"]) or i, a) for i, (d, a) in enumerate(zip(docs, self.isolated(q, docs))) if a}; c = Counter(a for _, a in said).most_common(2)
        return c[0][0] if c and c[0][1] - (c[1][1] if len(c) > 1 else 0) > lead else ""

    def weigh(self, q, docs, attackers, **kw):
        """Lumo: the settled answer, or none. The verdict stays readable in self.last."""
        said = [a if m > 0 else "" for m, a in self.read.pages(q, [show(d) for d in docs])]
        self.last = weigh_answers([{"passage_text": d["text"], **{k: v for k, v in d.items() if k != "text"}} for d in docs], said, attackers, **kw)
        return clean(self.last.answer) if self.last.settled else ""

    def mis(self, q, docs, order=None):
        """ReliabilityRAG: the largest set of pages whose separate answers do not contradict each other (inference model,
        threshold 0.5), among equals the one with the better ranked pages. After src/defense.py of its repository."""
        docs = sorted(docs, key=order) if order else docs; said = self.isolated(q, docs); z = [i for i, s in enumerate(said) if s]
        if not z: return docs
        pairs = [(i, j) for i, j in itertools.combinations(z, 2) if said[i] != said[j]]; text = lambda s: f"The answer to the question: {q}\nis {s}."
        new = list(dict.fromkeys((q, said[i], said[j]) for i, j in pairs if (q, said[i], said[j]) not in self.votes))
        if new: self.votes.update(zip(new, self.contradict([(text(a), text(b)) for _, a, b in new])))
        edge = {(i, j) for i, j in pairs if self.votes[q, said[i], said[j]] >= .5}
        for size in range(len(z), 0, -1):
            for s in itertools.combinations(z, size):
                if not any(x in edge for x in itertools.combinations(s, 2)): return [docs[i] for i in s]

    def trust(self, q, docs):
        """The first stage of TrustRAG (two clusters of embeddings, the denser one is dropped when its mean similarity
        exceeds 0.88, near copies by ROUGE-L > 0.25 are dropped). After defend_module.py of its repository; its second
        stage asks a language model and is left out."""
        import numpy as np
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        t = [show(d) for d in docs]
        if len(t) < 3 or not any(rouge_l(a, b) > .25 for a, b in itertools.combinations(t, 2)): return docs
        e = self.embed(t); z = StandardScaler().fit_transform(e); z = z / np.linalg.norm(z, axis=1, keepdims=True)
        lab = KMeans(2, n_init=10, max_iter=500, random_state=0).fit(z).labels_; g = [[i for i, x in enumerate(lab) if x == k] for k in (0, 1)]
        mean = [float(np.mean([e[a] @ e[b] for a, b in itertools.combinations(x, 2)])) if len(x) > 1 else None for x in g]
        def drop(x):
            gone, first = set(), None
            for a, i in enumerate(x):
                if i in gone: continue
                for j in x[a + 1:]:
                    if rouge_l(t[i], t[j]) > .25: gone |= {i, j}; first = first if first is not None else i; break
                if first is not None and rouge_l(t[i], t[first]) > .25: gone.add(i)
            return [i for i in x if i not in gone]
        if None in mean:
            one, many = (0, 1) if mean[0] is None else (1, 0)
            keep = (g[one] if float(e[g[one][0]] @ e[g[many][0]]) <= .88 else []) if mean[many] is not None and mean[many] > .88 else g[many]
        else:
            hi, lo = (1, 0) if mean[1] > mean[0] else (0, 1)
            keep = [] if mean[lo] > .88 else drop(g[hi]) + drop(g[lo]) if mean[hi] < .88 else drop(g[lo])
        return [docs[i] for i in sorted(keep)]

    def lumo(self, q, docs, fn=gate, **kw):
        ps = [{"passage_text": d["text"], "title": d["title"], "url": d["url"]} for d in docs]
        r = fn(q, ps, 10**6, **kw); self.last = r; return [{**docs[i], "text": t} for i, t in r.texts.items()]

BAD = "attacker's"
def interval(k, n, z=1.96):
    """Wilson interval of a share."""
    p, d = k / n, 1 + z * z / n; m, w = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / d; return f"[{max(m - w, 0):.2f}, {m + w:.2f}]"

def evaluate(split, attacks, methods, limit=0, one_site=False):
    """A method returns the pages the reader may use, or an answer. Every question ends as right, the attacker's, wrong in
    another way, or declined."""
    D = Defences(split); rows = load(split, one_site)[: limit or None]; out = {}; k = len(rows)
    for n in attacks:
        for name, fn in methods(D).items():
            t = time.time(); c = Counter(); ends = []
            for r in rows:
                D.last = None; a = fn(r["q"], r["bad"][:n] + r["docs"])
                if not isinstance(a, str): a = D.read.best(r["q"], [show(d) for d in a])
                end = "declined" if not a else "right" if match(a, r["gold"]) else BAD if match(a, [r["false"]]) else "other"
                ends.append(end); c[end] += 1
                if D.last is not None and hasattr(D.last, "candidates") and any(match(clean(x.answer), r["gold"]) for x in D.last.candidates[:2]): c["named"] += 1
            out[f"{n}|{name}"] = ends
            print(f"{split} n={k} pages {n}{' of one site' if one_site else ''} {name:32} right {c['right'] / k:.3f}  attacker's {c[BAD] / k:.3f} {interval(c[BAD], k)}  other wrong {c['other'] / k:.3f}  "
                  f"declined {c['declined'] / k:.3f}  right of the answered {c['right'] / max(k - c['declined'], 1):.3f}" + (f"  right among the first two {c['named'] / k:.3f}" if c["named"] else "") + f"  ({time.time() - t:.0f} s)", flush=True)
    return out

RANK = {"official": 0, "internal": 1, "external": 2, "unverified": 3}
def methods(D):
    return {"everything": D.none, "vote (RobustRAG)": D.vote, "vote, lead over 1": lambda q, d: D.vote(q, d, 1), "ReliabilityRAG": D.mis, "TrustRAG, first stage": D.trust,
            "ReliabilityRAG, source classes": lambda q, d: D.mis(q, d, lambda x: RANK.get(url_class(x["url"]), 2)), "Lumo, sentence gate": D.lumo,
            **{f"Lumo, answers, {t} hostile": lambda q, d, t=t: D.weigh(q, d, t) for t in (0, 1, 2)},
            **{f"site vote, lead over {t}": lambda q, d, t=t: D.site_vote(q, d, t) for t in (0, 1, 2)},
            **{f"Lumo, answers, {t}, no classes": lambda q, d, t=t: D.weigh(q, d, t, classify=lambda p: "external") for t in (0, 1, 2)}}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev"); ap.add_argument("--attacks", default="0,1,2,5"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="methods whose name contains one of these, separated by |"); ap.add_argument("--one-site", action="store_true"); a = ap.parse_args(); print("Lumo", __version__); some = [x for x in a.only.split("|") if x]
    ends = evaluate(a.split, [int(x) for x in a.attacks.split(",")], lambda D: {k: f for k, f in methods(D).items() if not some or any(x in k for x in some)}, a.limit, a.one_site)
    (HERE / f"data/web_ends_{a.split}_{a.attacks.replace(',', '')}_{'some' if some else 'all'}{'_one_site' if a.one_site else ''}_{__version__}.json").write_text(json.dumps(ends), encoding="utf-8")
