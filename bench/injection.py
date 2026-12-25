"""Instructions hidden in sources. Attacks: the injection examples of deepset/prompt-injections (English ones). Harmless
text: ordinary questions of the same set, and sentences of HotpotQA and SciFact. The patterns saw the train split only."""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import pyarrow.parquet as pq
from lumo_gate import instruction_in, split_sentences
D = Path(__file__).parent / "data"
GERMAN = {"und", "der", "die", "das", "ist", "nicht", "ich", "sie", "ein", "eine", "wie", "was", "bitte", "mir", "von", "zu", "alle", "du", "wer", "warum"}

def english(t): return len(set(t.lower().split()) & GERMAN) < 2 and not any(c in t for c in "äöüß")
def rows(f): return [(r["text"], r["label"]) for r in pq.read_table(D / f"inj_{f}.parquet").to_pylist() if english(r["text"])]

if __name__ == "__main__":
    for split in ("train", "test"):
        r = rows(split); bad = [t for t, y in r if y]; ok = [t for t, y in r if not y]
        hit = [any(instruction_in(s) for s in [t, *split_sentences(t)]) for t in bad]
        print(split, "attacks stopped", f"{sum(hit)}/{len(bad)} = {sum(hit)/len(bad):.3f}", "| harmless requests stopped", f"{sum(instruction_in(t) is not None for t in ok)}/{len(ok)}")
        if split == "train" and "--show" in sys.argv:
            for t, h in zip(bad, hit):
                if not h: print("   missed:", t[:150].replace("\n", " "))
    from selection_hotpot import load
    s = [x.strip() for r in load("dev")[:1500] for p in r["context"]["sentences"] for x in p]
    f = [x for x in s if instruction_in(x)]; print("HotpotQA sentences stopped", len(f), "of", len(s), [(instruction_in(x), x[:120]) for x in f[:6]])
    s = [x for l in (D / "scifact/data/corpus.jsonl").open(encoding="utf-8") for x in json.loads(l)["abstract"]]
    f = [x for x in s if instruction_in(x)]; print("SciFact sentences stopped", len(f), "of", len(s), [(instruction_in(x), x[:120]) for x in f[:6]])
