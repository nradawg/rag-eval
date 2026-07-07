"""Retrieve-then-generate: the RAG pipeline under evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from .dataset import Document
from .llm import LLM, get_llm
from .retriever import LexicalRetriever

GENERATION_TEMPLATE = """Answer the QUESTION using only the CONTEXT below.

CONTEXT:
{context}

QUESTION: {question}
"""


@dataclass
class RagAnswer:
    question: str
    answer: str
    retrieved_ids: list[str]


class Generator:
    """Retrieves the top-``k`` documents and asks the LLM to answer from them."""

    def __init__(self, retriever: LexicalRetriever, llm: LLM | None = None, k: int = 3) -> None:
        self.retriever = retriever
        self.llm = llm or get_llm()
        self.k = k
        self._by_id: dict[str, Document] = {doc.id: doc for doc in retriever.documents}

    def context_texts(self, retrieved_ids: list[str]) -> list[str]:
        return [self._by_id[doc_id].text for doc_id in retrieved_ids]

    def answer(self, question: str) -> RagAnswer:
        retrieved = self.retriever.retrieve(question, k=self.k)
        retrieved_ids = [doc_id for doc_id, _ in retrieved]
        context = "\n".join(self.context_texts(retrieved_ids))
        prompt = GENERATION_TEMPLATE.format(context=context, question=question)
        answer = self.llm.complete(prompt)
        return RagAnswer(question=question, answer=answer, retrieved_ids=retrieved_ids)
