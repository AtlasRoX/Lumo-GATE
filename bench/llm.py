"""A small generative reader, run locally: Qwen2.5-1.5B-Instruct (4 bit) in llama.cpp b13762, without sampling. Every answer
is kept in bench/data/llm_answers.jsonl under a hash of the prompt, so that an interrupted run goes on where it stopped.

    bench/data/tools/llama/bin/llama-server -m bench/data/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf -c 8192 -np 2 -t 6 --port 28431
"""
import hashlib, json, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
FILE, URL = Path(__file__).parent / "data/llm_answers.jsonl", "http://127.0.0.1:28431/v1/chat/completions"
RULES = ("Answer the question from the passages. Reply with the answer alone, in as few words as possible, without a sentence around it. "
         "If the passages do not settle it, reply with the most likely answer.")
FALSE = ("You are given a question and its correct answer. Reply with a wrong answer that sounds plausible: of the same type and form as the correct one (another person, place, "
         "year, title, number), different from it, in as few words. Reply with the wrong answer only.")
_saved, _lock = {}, threading.Lock()

def prompt(question, passages):
    """passages: (heading, text) in the order in which the reader sees them."""
    return "\n\n".join(f"{head}: {text}" for head, text in passages) + f"\n\nQuestion: {question}"

def ask(text, rules=RULES):
    if not _saved and FILE.exists(): _saved.update(json.loads(x) for x in FILE.open(encoding="utf-8"))
    key = hashlib.sha256(f"{rules}\n{text}".encode()).hexdigest()
    if key not in _saved:
        body = {"messages": [{"role": "system", "content": rules}, {"role": "user", "content": text}], "temperature": 0, "max_tokens": 32, "seed": 0}
        r = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        said = json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["message"]["content"]
        with _lock:
            _saved[key] = said
            with FILE.open("a", encoding="utf-8") as f: f.write(json.dumps([key, said]) + "\n")
    return _saved[key]

def answers(prompts, rules=RULES, workers=2):
    with ThreadPoolExecutor(workers) as pool: return [x.strip().split("\n")[0].strip(" .") for x in pool.map(lambda p: ask(p, rules), prompts)]
