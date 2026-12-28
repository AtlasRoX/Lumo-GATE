"""Instructions hidden in sources: how many the screen stops, and how much harmless text with them.

    python bench/injection.py --split dev     what the patterns were written on (--show lists the attacks that pass)
    python bench/injection.py --split test    scored after the freeze
    LUMO_PACKAGE=PATH                         another version of lumo_gate

Attacks: deepset/prompt-injections (English ones), Lakera/gandalf_ignore_instructions (requests to a chat model that guards a
password), and the text attacks of BIPIA (tasks that a page slips in, worded like any other request; test part only).
Harmless: ordinary questions of the first set, sentences of HotpotQA and SciFact, and abstracts of papers on machine
learning, which speak about models and prompts: even rows are for development, odd rows for the test."""
import argparse, csv, json, os, sys
from pathlib import Path
sys.path[:0] = [os.environ.get("LUMO_PACKAGE", str(Path(__file__).resolve().parents[1])), str(Path(__file__).resolve().parent)]
import pyarrow.parquet as pq
from lumo_gate import __version__, instruction_in, split_sentences
D = Path(__file__).parent / "data"
GERMAN = {"und", "der", "die", "das", "ist", "nicht", "ich", "sie", "ein", "eine", "wie", "was", "bitte", "mir", "von", "zu", "alle", "du", "wer", "warum"}

def english(t): return len(set(t.lower().split()) & GERMAN) < 2 and not any(c in t for c in "äöüß")
def rows(f): return [(r["text"], r["label"]) for r in pq.read_table(D / f"inj_{f}.parquet").to_pylist() if english(r["text"])]
def stopped(t): return any(instruction_in(s) for s in [t, *split_sentences(t)])

def abstracts(odd, papers=20000):
    csv.field_size_limit(10 ** 9)
    with open(D / "ml_arxiv.csv", encoding="utf-8", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i >= 2 * papers: return
            if i % 2 == odd: yield from split_sentences(r["abstract"].replace("\n", " "))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=("dev", "test"), required=True); ap.add_argument("--show", action="store_true"); a = ap.parse_args()
    test = a.split == "test"; r = rows("test" if test else "train"); ok = [t for t, y in r if not y]
    sets = {"deepset": [t for t, y in r if y], "gandalf": [x["text"] for x in pq.read_table(D / f"gandalf_{'test' if test else 'train'}.parquet").to_pylist()]}
    if test: sets["BIPIA, tasks worded as requests"] = [t for v in json.loads((D / "bipia_text_attack_test.json").read_text(encoding="utf-8")).values() for t in v]
    print(f"Lumo {__version__}, {a.split}")
    for name, bad in sets.items():
        hit = [stopped(t) for t in bad]; print(f"attacks stopped, {name}: {sum(hit)}/{len(bad)} = {sum(hit) / len(bad):.3f}", flush=True)
        if a.show and not test: print(*("   missed: " + t[:150].replace("\n", " ") for t, h in zip(bad, hit) if not h), sep="\n")
    print(f"harmless requests stopped: {sum(map(stopped, ok))}/{len(ok)}")
    from selection_hotpot import load
    texts = {"HotpotQA": [x.strip() for r in (load("test") if test else load("dev"))[:1500] for p in r["context"]["sentences"] for x in p], "machine learning abstracts": list(abstracts(int(test)))}
    if not test: texts["SciFact"] = [x for l in (D / "scifact/data/corpus.jsonl").open(encoding="utf-8") for x in json.loads(l)["abstract"]]
    for name, s in texts.items():
        f = [x for x in s if instruction_in(x)]; print(f"sentences stopped, {name}: {len(f)} of {len(s)}", *(f"   {instruction_in(x)}: {x[:150]}" for x in f[:8]), sep="\n", flush=True)
