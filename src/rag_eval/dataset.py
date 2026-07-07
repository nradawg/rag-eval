"""RAG dataset types and JSONL loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    """A single retrievable passage in the corpus."""

    id: str
    text: str

    @classmethod
    def from_dict(cls, d: dict) -> Document:
        return cls(id=str(d["id"]), text=d["text"])


@dataclass
class QAExample:
    """A labeled question.

    ``relevant_doc_ids`` names the corpus documents a human considers relevant to the
    question; these are the ground truth the retrieval metrics are scored against.
    """

    id: str
    question: str
    gold_answer: str
    relevant_doc_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> QAExample:
        return cls(
            id=str(d["id"]),
            question=d["question"],
            gold_answer=d["gold_answer"],
            relevant_doc_ids=[str(x) for x in d.get("relevant_doc_ids", [])],
        )


def _load_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def load_documents(path: str | Path) -> list[Document]:
    """Load a ``.jsonl`` corpus of ``{"id", "text"}`` documents."""
    return [Document.from_dict(r) for r in _load_jsonl(path)]


def load_qa(path: str | Path) -> list[QAExample]:
    """Load a ``.jsonl`` file of labeled QA examples."""
    return [QAExample.from_dict(r) for r in _load_jsonl(path)]
