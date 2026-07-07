from pathlib import Path

from rag_eval import (
    Generator,
    LexicalRetriever,
    MockLLM,
    RagEvaluator,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
    load_documents,
    load_qa,
)
from rag_eval.pipeline import METRIC_NAMES

DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS = load_documents(DATA / "corpus.jsonl")
QA = load_qa(DATA / "qa.jsonl")


def test_retriever_ranks_relevant_doc_first():
    retriever = LexicalRetriever(CORPUS)
    ranked = retriever.retrieve("What is the capital of France?", k=3)
    ids = [doc_id for doc_id, _ in ranked]
    assert ids[0].startswith("fr")
    assert all(i.startswith("fr") for i in ids)
    assert ranked[0][1] > 0  # relevant doc has positive lexical score


def test_context_precision_and_recall_math():
    # 2 of 3 retrieved are relevant; 2 of 2 relevant were retrieved.
    assert context_precision(["a", "b", "c"], ["a", "b"]) == 2 / 3
    assert context_recall(["a", "b", "c"], ["a", "b"]) == 1.0
    # No overlap.
    assert context_precision(["x", "y"], ["a"]) == 0.0
    assert context_recall(["x", "y"], ["a"]) == 0.0
    # Edge cases return 0 instead of dividing by zero.
    assert context_precision([], ["a"]) == 0.0
    assert context_recall(["a"], []) == 0.0


def test_faithfulness_high_for_grounded_answer_low_for_offtopic():
    context = ["Paris is the capital of France and sits on the Seine river."]
    grounded = faithfulness("Paris is the capital of France.", context)
    offtopic = faithfulness("Tokyo is the capital of Japan and hosts elephants.", context)
    assert grounded > 0.9
    assert offtopic < grounded


def test_answer_relevancy_prefers_ontopic_answer():
    question = "What is the capital of France?"
    gold = "The capital of France is Paris."
    on = answer_relevancy("The capital of France is Paris.", question, gold)
    off = answer_relevancy("Bananas grow in tropical climates.", question, gold)
    assert on > off
    assert 0.0 <= on <= 1.0
    assert off == 0.0


def test_mock_generation_is_deterministic_and_grounded():
    retriever = LexicalRetriever(CORPUS)
    gen = Generator(retriever, llm=MockLLM(), k=3)
    a = gen.answer("At what temperature does water boil?")
    b = gen.answer("At what temperature does water boil?")
    assert a.answer == b.answer
    assert "100 degrees Celsius" in a.answer  # answer lifted from retrieved context
    contexts = gen.context_texts(a.retrieved_ids)
    assert faithfulness(a.answer, contexts) > 0.9


def test_full_pipeline_metrics_in_range():
    report = RagEvaluator(CORPUS, QA).run()
    assert len(report.rows) == len(QA)
    for metric in METRIC_NAMES:
        assert 0.0 <= report.means[metric] <= 1.0


def test_pipeline_passes_thresholds_on_curated_data():
    report = RagEvaluator(CORPUS, QA).run()
    # Corpus + QA are curated so retrieval and grounded generation clear the bars.
    assert report.passed["context_precision"]
    assert report.passed["context_recall"]
    assert report.passed["faithfulness"]
    assert report.overall_pass


def test_thresholds_failing_metric_flips_overall_pass():
    report = RagEvaluator(CORPUS, QA).run()
    report.passed["faithfulness"] = False
    assert not report.overall_pass
