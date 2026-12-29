"""The gate is deterministic: Python orders a set of words anew in every process, and no result may depend on that."""
import os
import subprocess
import sys
from pathlib import Path

PROGRAM = """
from lumo_gate.admission import relevance
words = "alloy bridge copper density engine furnace glacier hammer iron joint kiln ladder magnet nickel oxide".split()
question = "which " + " ".join(words)
text = [" ".join(words[: k % 15 + 1]) + " is described here" for k in range(0, 40, 3)] + ["nothing of the kind", "oxide"] * 2
heads = [" ".join(words[i:] + words[:i]) for i in range(len(text))]
print([repr(x) for x in relevance(question, text, heads)])
"""


def test_scores_do_not_depend_on_the_hash_seed():
    root = str(Path(__file__).resolve().parents[1])
    runs = [subprocess.Popen([sys.executable, "-c", PROGRAM], cwd=root, env={**os.environ, "PYTHONHASHSEED": str(seed)}, stdout=subprocess.PIPE, text=True)
            for seed in range(1, 5)]
    said = {p.communicate(timeout=60)[0] for p in runs}
    assert len(said) == 1 and said != {""}
