"""The evaluator: run the RAG pipeline over the QA set and grade every example."""

from __future__ import annotations

from dataclasses import dataclass, field

from .dataset import Document, QAExample
from .generator import Generator
from .llm import LLM, get_llm
from .metrics import answer_relevancy, context_precision, context_recall, faithfulness
from .retriever import LexicalRetriever

METRIC_NAMES = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


@dataclass
class EvalThresholds:
    """Minimum acceptable mean score per metric."""

    faithfulness: float = 0.9
    context_precision: float = 0.8
    context_recall: float = 0.8
    answer_relevancy: float = 0.4

    def get(self, metric: str) -> float:
        return getattr(self, metric)


@dataclass
class ExampleRow:
    qa_id: str
    question: str
    retrieved_ids: list[str]
    scores: dict[str, float]


@dataclass
class EvalReport:
    rows: list[ExampleRow]
    means: dict[str, float]
    thresholds: EvalThresholds
    passed: dict[str, bool] = field(default_factory=dict)

    @property
    def overall_pass(self) -> bool:
        return all(self.passed.values())


class RagEvaluator:
    """Evaluates a lexical-retrieval RAG pipeline against a labeled QA set."""

    def __init__(
        self,
        documents: list[Document],
        qa: list[QAExample],
        llm: LLM | None = None,
        k: int = 3,
        thresholds: EvalThresholds | None = None,
    ) -> None:
        self.qa = list(qa)
        self.thresholds = thresholds or EvalThresholds()
        self.retriever = LexicalRetriever(documents)
        self.generator = Generator(self.retriever, llm=llm or get_llm(), k=k)

    def run(self) -> EvalReport:
        rows: list[ExampleRow] = []
        for example in self.qa:
            result = self.generator.answer(example.question)
            contexts = self.generator.context_texts(result.retrieved_ids)
            scores = {
                "context_precision": context_precision(
                    result.retrieved_ids, example.relevant_doc_ids
                ),
                "context_recall": context_recall(
                    result.retrieved_ids, example.relevant_doc_ids
                ),
                "faithfulness": faithfulness(result.answer, contexts),
                "answer_relevancy": answer_relevancy(
                    result.answer, example.question, example.gold_answer
                ),
            }
            rows.append(
                ExampleRow(
                    qa_id=example.id,
                    question=example.question,
                    retrieved_ids=result.retrieved_ids,
                    scores=scores,
                )
            )

        n = len(rows)
        means = {
            metric: (sum(r.scores[metric] for r in rows) / n if n else 0.0)
            for metric in METRIC_NAMES
        }
        passed = {metric: means[metric] >= self.thresholds.get(metric) for metric in METRIC_NAMES}
        return EvalReport(rows=rows, means=means, thresholds=self.thresholds, passed=passed)
