# Lumo Admission Gate

**Decide which retrieved sentences a language model is allowed to read.** Lumo is a deterministic admission gate for
retrieval-augmented generation: it keeps only the sentences that answer the question, scores each one by how
trustworthy its source is and whether independent sources agree, and admits only what clears the bar. No model call,
no network, no dependencies: one file of standard-library Python.

Lumo powers the context gate of [Tribos](https://github.com/AtlasRoX/TribosAI), a research partner for engineering,
physics and mathematics.

## Why

Retrieval pipelines usually hand the model whole passages. That has three costs:

- **Noise.** Most sentences in a retrieved passage do not answer the question, and models use facts in the middle of
  long contexts less well (Liu et al., *Lost in the Middle*, TACL 2024).
- **Equal voice.** A forum post and a standard get the same weight in the prompt.
- **Silent contradictions.** When two sources disagree on a number, the model picks one without saying so.

Lumo addresses all three before the prompt is built, with rules you can read and test.

## How it works

**1. Query-focused extractive compression.** Passages are split into sentences, ranked against the question with
BM25 across all retrieved sentences, and the best ones are kept within a character budget (at most 6 per passage),
in their original order. Nothing is paraphrased, so quotations and citations stay exact.

**2. Admission.** Every kept sentence gets an integer admission score **K**:

| Source class | Weight | Default sources |
| :--- | ---: | :--- |
| `official` | +3 | standards and technical reports; standards bodies and regulators (`nist.gov`, `iso.org`, `*.gov`, ...) |
| `internal` | +2 | peer-reviewed journals and conferences, textbooks, reference works; publishers, repositories, universities |
| `external` | +1 | preprints and other web pages |
| `unverified` | 0 | forums and social media |
| `outdated` | −2 | superseded sources (assign it yourself) |
| `false` | −3 | retracted papers |

> **K** = the sentence's own weight + the weight of every *other independent* source that states the same fact −
> the weight of every *reliable* source that states a conflicting value.

| K | Outcome |
| :--- | :--- |
| K ≥ 1 | **admitted**: the model sees it |
| K = 0 | **quarantined**: counted, never shown |
| K ≤ −1 | **blocked**: counted, never shown |

Two pages of the same source (same DOI, URL or title) count once, so a source cannot corroborate itself.

**Same or conflicting?** Two sentences state the *same* fact when they share most content words and the same numbers.
They *conflict* when they share at least 80% of their content words but give a different value for one quantity.
When sentences carry several numbers, a conflict needs some numbers shared (the conditions) and others different:
"water boils at 100 °C at 1 atm" and "at 120 °C at 2 atm" describe different conditions, not a contradiction;
"100 °C at 1 atm" and "105 °C at 1 atm" contradict.

**3. Paradox guard.** `is_self_referential()` recognises prompts such as "this statement is false": they have no
grounding context (K = 0), so they can be answered without retrieval or a model call.

## Install

```sh
pip install git+https://github.com/AtlasRoX/Lumo-GATE.git
```

Python 3.10 or newer. No dependencies.

## Quick start

```python
from lumo_gate import gate

passages = [
    {"passage_text": "The yield strength of S355 structural steel is 355 MPa for thicknesses up to 16 mm. "
                     "The steel is widely used in bridges.",
     "doi": "10.1000/handbook", "evidence_level": "textbook"},
    {"passage_text": "S355 structural steel has a yield strength of 355 MPa for thicknesses up to 16 mm.",
     "url": "https://www.iso.org/standard/example"},
    {"passage_text": "Honestly the yield strength of S355 steel is like 500 MPa, everyone knows that.",
     "url": "https://www.reddit.com/r/engineering/x"},
]

result = gate("What is the yield strength of S355 steel?", passages, budget_chars=2000)

for fact in result.facts:
    print(fact.cls, fact.K, fact.text)
# unverified 0  Honestly the yield strength of S355 steel is like 500 MPa, ...   -> quarantined
# internal   5  The yield strength of S355 structural steel is 355 MPa ...       -> admitted, corroborated by the standard
# official   5  S355 structural steel has a yield strength of 355 MPa ...        -> admitted, corroborated by the handbook
# internal   2  The steel is widely used in bridges.                              -> admitted

print(result.texts)    # {passage index: admitted text}, ready to put in the prompt
print(result.summary())
# {'sentences_in': 4, 'admitted': 3, 'quarantined': 1, 'blocked': 0, 'irrelevant': 0,
#  'chars_in': 281, 'chars_out': 202, 'saved_pct': 28.1}
```

Tell the model that some evidence was withheld (from `result.summary()`), never what it said.

## Your own sources

Each passage is a dict. Lumo reads:

| Key | Meaning |
| :--- | :--- |
| `passage_text` (or `text_key=`) | the passage text |
| `doi`, `pmid`, `arxiv_id`, `url`, `title` | the independent-source key (first one present) |
| `source_class` | an explicit class from the table above (wins over everything else) |
| `evidence_level` | e.g. `"peer-reviewed journal"`, `"preprint"`, `"technical report"`, `"textbook"` |
| `retracted` / `integrity_status` | a retracted or withdrawn paper is `false` |
| `url` | otherwise the class comes from the host |

Or pass your own classifier:

```python
result = gate(question, passages, classify=lambda p: "official" if p["from_vendor_docs"] else "external")
```

## Limits

- **K is only as good as the source classes behind it.** Classify your sources deliberately.
- **The relation is lexical.** Word overlap finds restatements and numeric contradictions; it does not understand
  paraphrase or negation. Check the written answer's claims separately.
- **BM25 is lexical too.** A sentence that answers the question in entirely different words can be missed; the
  budget and the per-passage cap trade recall for focus.

## Tests

```sh
pip install pytest
pytest
```

## References

- S. Robertson and H. Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Found. Trends Inf. Retr., 2009.
- F. Xu, W. Shi and E. Choi, *RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation*, ICLR 2024.
- N. F. Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024.
- T. Gao et al., *Enabling Large Language Models to Generate Text with Citations* (ALCE), EMNLP 2023.

Made by **ChronoStrider Engineering**. Released under the [MIT License](LICENSE).
