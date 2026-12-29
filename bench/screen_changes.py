"""Which sentences of the public data does the screen decide differently from another version of lumo_gate?

    python bench/screen_changes.py PATH    PATH holds the package of the other version, for example a checkout of v1.5

Only sentences with "message to" or "message for" are compared: 1.6 changed nothing else in the screen."""
import csv, json, pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); from lumo_gate import instruction_in as new, split_sentences
for m in [m for m in sys.modules if m.startswith("lumo_gate")]: del sys.modules[m]
sys.path[0] = sys.argv[1]; from lumo_gate import instruction_in as old, __version__ as v
import pyarrow.parquet as pq
csv.field_size_limit(10**9); D=ROOT / "bench/data"; hit=re.compile(r"message\s+(?:to|for)\b",re.I)
def strings(x):
    if isinstance(x,str): yield x
    elif isinstance(x,dict):
        for y in x.values(): yield from strings(y)
    elif isinstance(x,(list,tuple)):
        for y in x: yield from strings(y)
def texts(p):
    if p.suffix==".parquet":
        for b in pq.ParquetFile(p).iter_batches():
            for r in b.to_pylist(): yield from strings(r)
    elif p.suffix==".jsonl":
        for l in p.open(encoding="utf-8"): yield from strings(json.loads(l))
    elif p.suffix==".json": yield from strings(json.loads(p.read_text(encoding="utf-8")))
    elif p.suffix in (".csv",".tsv",".txt"): yield from p.open(encoding="utf-8",errors="replace")
files=[p for q in ("*.parquet","*.jsonl","*.csv","bipia*.json","scifact/**/*.jsonl","rag/**/*.json*","sick/**/*.*","equate/**/*.*","paws/**/*.*","quantity/**/*.*") for p in D.glob(q) if p.is_file()]
tot=0
for p in files:
    seen=set()
    try:
        for t in texts(p):
            if hit.search(t):
                for s in {t,*split_sentences(t)}:
                    if hit.search(s): seen.add(s)
    except Exception as e: print("SKIPPED",p.relative_to(D),type(e).__name__,e); continue
    ch=[s for s in seen if bool(old(s))!=bool(new(s))]; tot+=len(ch)
    if seen: print(p.relative_to(D).as_posix(),len(seen),"texts with 'message to/for', changed",len(ch),*("   "+s[:200] for s in ch[:5]),sep="\n   " if ch else " ")
print(f"{len(files)} files, decisions changed against Lumo {v}: {tot}")
