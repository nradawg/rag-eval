# rag-eval

![CI](https://github.com/nradawg/rag-eval/actions/workflows/ci.yml/badge.svg)

**An offline-first RAG evaluation harness that scores retrieval and generation separately — so you can see whether a bad answer came from the retriever or the model.**

## Why this exists

Retrieval-augmented generation fails silently. When an answer is wrong, the cause is usually one of two things: the retriever fetched the wrong passages, or the model ignored (or contradicted) the passages it was given. A single end-to-end "is the answer good?" score can't tell those apart, so you can't tell what to fix. This harness grades the two halves independently — retrieval quality *and* generation quality — using RAGAS-style metrics (context precision/recall, faithfulness, answer relevancy). It runs fully offline with a deterministic mock model, so the numbers are reproducible in CI with no API key and no network.

## What it does

- **Splits the score by stage.** Two retrieval metrics (`context_precision`, `context_recall`) and two generation metrics (`faithfulness`, `answer_relevancy`), each a float in `[0, 1]`, so a regression points at the stage that caused it.
- **Faithfulness via claim grounding.** The answer is split into claims and each is checked for support against the retrieved context — catching the model that invents facts the passages don't back.
- **Offline, deterministic retrieval.** A lexical (token-overlap) retriever with no embeddings, no model downloads, and no network calls.
- **A threshold gate.** Every metric is checked against a configurable bar and the run reports PASS/FAIL per metric and overall — drop-in for a CI check.
- **Offline-first.** Ships a deterministic `MockLLM`, so tests and CI are green with **no API key and no network**. Swap to real Claude with one env var.

## Quickstart

```bash
pip install -e .
python examples/demo.py
```

Output (produced entirely by the offline `MockLLM` on the bundled 15-doc corpus and 10-question set):

```
=== RAG evaluation (mean over 10 questions) ===
metric             mean_score  threshold  status
-----------------  ----------  ---------  ------
context_precision  1.000       0.80       PASS
context_recall     1.000       0.80       PASS
faithfulness       1.000       0.90       PASS
answer_relevancy   0.739       0.40       PASS

[PASS] All metrics met their thresholds.
```

The bundled corpus is curated so the lexical retriever returns the relevant passages for every question (precision/recall `1.000`), and the mock generator answers by lifting the most on-topic sentence out of that context — so `faithfulness` is `1.000` by construction. `answer_relevancy` sits at `0.739`: the answers are grounded and on-topic but phrased differently from the gold answers, which is exactly the kind of partial-credit signal the metric is meant to produce. These numbers come from the offline `MockLLM`, not from any external benchmark.

You can also run it on your own data:

```bash
rag-eval path/to/dataset_dir     # dir with corpus.jsonl and qa.jsonl
```

`corpus.jsonl` lines are `{"id", "text"}`; `qa.jsonl` lines are `{"id", "question", "gold_answer", "relevant_doc_ids": [...]}`.

## How it works / design decisions

- **Per-metric, per-stage.** Retrieval and generation are graded on separate axes because they fail for different reasons and get fixed in different code. Averaging them into one number hides which one moved.
- **Offline heuristics over a live judge.** Each metric is a small deterministic function — set overlap for retrieval, claim-token grounding for faithfulness, a blend of gold-answer overlap and question-keyword coverage for relevancy. That means every test asserts on real, reproducible numbers with no flaky network and no key in CI.
- **Faithfulness = claim grounding.** The answer is split into sentence-level claims; a claim counts as supported when at least 60% of its content tokens appear in the retrieved context. An answer copied from the context scores `1.0`; an answer that introduces unsupported entities is penalized.
- **Lexical retrieval on purpose.** Deterministic token-overlap ranking keeps the corpus fully reproducible and dependency-free. The retriever is an interface you can swap for a real vector store while keeping the same metrics.

## Using a real model

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-...      # never commit this; .env is gitignored
export ANTHROPIC_MODEL=claude-opus-4-8   # optional
python examples/demo.py
```

The `anthropic` SDK is an optional dependency, imported lazily only when this provider is selected. Only the generation step routes to the model; retrieval and all metrics stay offline and deterministic.

## Results / metrics

For each question the harness records the retrieved doc ids and the four metric scores, then reports the mean per metric with a PASS/FAIL verdict against `EvalThresholds` (defaults: faithfulness `0.9`, context precision/recall `0.8`, answer relevancy `0.4`). All numbers above are from the bundled `MockLLM` demo — point it at your own corpus and labeled questions for meaningful figures.

## Roadmap

- Pluggable retrievers (BM25, vector store) behind the current retriever interface.
- Per-question drill-down output and an HTML report.
- LLM-as-judge faithfulness as an optional backend alongside the offline heuristic.
- Confidence intervals on the metric means.
- Answer-correctness metric scored against the gold answer.

---
MIT © 2026 Nick Raddon
