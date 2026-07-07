"""Offline, deterministic lexical retriever.

No embeddings, no model downloads, no network. Documents are scored by the summed
term frequency of the query's content tokens, which is enough to make a curated
corpus retrievable and keeps the whole pipeline reproducible in CI.
"""

from __future__ import annotations

import re
from collections import Counter

from .dataset import Document

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stopword set so ubiquitous words don't dominate the lexical score.
STOPWORDS = frozenset(
    """a an and are as at be by for from has have how in into is it its of on or that
    the to was were what when where which who why will with does do did you your""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization."""
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords removed."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


class LexicalRetriever:
    """Ranks documents by summed query-term frequency."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = list(documents)
        self._counts: dict[str, Counter[str]] = {
            doc.id: Counter(tokenize(doc.text)) for doc in self.documents
        }

    def score(self, doc_id: str, query_terms: list[str]) -> int:
        counts = self._counts[doc_id]
        return sum(counts[t] for t in query_terms)

    def retrieve(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        """Return the top-``k`` ``(doc_id, score)`` pairs, ties broken by doc id."""
        query_terms = content_tokens(query)
        scored = [(doc.id, float(self.score(doc.id, query_terms))) for doc in self.documents]
        # Sort by score descending, then doc id ascending for deterministic ties.
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]
