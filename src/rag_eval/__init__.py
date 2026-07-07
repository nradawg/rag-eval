"""rag-eval: offline-first RAG evaluation with per-metric retrieval and generation scores."""

from .dataset import Document, QAExample, load_documents, load_qa
from .generator import Generator, RagAnswer
from .llm import MockLLM, get_llm
from .metrics import answer_relevancy, context_precision, context_recall, faithfulness
from .pipeline import EvalReport, EvalThresholds, RagEvaluator
from .retriever import LexicalRetriever

__version__ = "0.1.0"

__all__ = [
    "Document",
    "QAExample",
    "load_documents",
    "load_qa",
    "Generator",
    "RagAnswer",
    "MockLLM",
    "get_llm",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "faithfulness",
    "EvalReport",
    "EvalThresholds",
    "RagEvaluator",
    "LexicalRetriever",
]
