"""Run the RAG evaluator on the bundled corpus + QA set with the offline MockLLM.

    python examples/demo.py
"""

from pathlib import Path

from rag_eval import RagEvaluator, load_documents, load_qa
from rag_eval.report import render

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    documents = load_documents(DATA / "corpus.jsonl")
    qa = load_qa(DATA / "qa.jsonl")
    report = RagEvaluator(documents, qa).run()
    print(render(report))


if __name__ == "__main__":
    main()
