"""RAG evaluation metrics.

Every metric is a deterministic, offline heuristic returning a float in ``[0, 1]``.
Two grade retrieval (``context_precision``, ``context_recall``) and two grade
generation (``faithfulness``, ``answer_relevancy``, RAGAS-style). None of them call a
model or the network, so the whole suite is reproducible in CI.
"""

from __future__ import annotations

import re

from .retriever import content_tokens

_SENT_RE = re.compile(r"[^.!?]+[.!?]?")


def _sentences(text: str) -> list[str]:
    sents = [s.strip() for s in _SENT_RE.findall(text) if s.strip()]
    return sents or ([text.strip()] if text.strip() else [])


def context_precision(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Precision@k: fraction of retrieved documents that are relevant."""
    if not retrieved_ids:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(1 for doc_id in retrieved_ids if doc_id in relevant)
    return hits / len(retrieved_ids)


def context_recall(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Recall: fraction of relevant documents that were retrieved."""
    if not relevant_ids:
        return 0.0
    retrieved = set(retrieved_ids)
    hits = sum(1 for doc_id in set(relevant_ids) if doc_id in retrieved)
    return hits / len(set(relevant_ids))


def faithfulness(answer: str, context_texts: list[str], support_threshold: float = 0.6) -> float:
    """Claim grounding: is the answer supported by the retrieved context?

    The answer is split into claims (sentences). Each claim's support is the fraction
    of its content tokens present in the concatenated context. A claim counts as
    supported when that fraction is at least ``support_threshold``; the score is the
    mean over claims. An answer copied from the context scores ``1.0``.
    """
    context_vocab = set()
    for text in context_texts:
        context_vocab.update(content_tokens(text))
    if not context_vocab:
        return 0.0

    claims = _sentences(answer)
    if not claims:
        return 0.0

    supported = 0.0
    for claim in claims:
        tokens = content_tokens(claim)
        if not tokens:
            # A claim with no content tokens makes no factual assertion; treat as grounded.
            supported += 1.0
            continue
        fraction = sum(1 for t in tokens if t in context_vocab) / len(tokens)
        supported += 1.0 if fraction >= support_threshold else fraction
    return supported / len(claims)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def answer_relevancy(answer: str, question: str, gold_answer: str) -> float:
    """Does the answer address the question?

    Blends token overlap with the gold answer (does it say the right thing) and
    coverage of the question's keywords (does it stay on topic):
    ``0.5 * jaccard(answer, gold) + 0.5 * coverage(question_keywords in answer)``.
    """
    answer_set = set(content_tokens(answer))
    gold_set = set(content_tokens(gold_answer))
    question_keywords = set(content_tokens(question))

    overlap = _jaccard(answer_set, gold_set)
    if question_keywords:
        covered = sum(1 for kw in question_keywords if kw in answer_set)
        coverage = covered / len(question_keywords)
    else:
        coverage = 0.0
    return max(0.0, min(1.0, 0.5 * overlap + 0.5 * coverage))
