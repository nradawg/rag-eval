"""Command-line entry point: ``rag-eval [dataset_dir]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .dataset import load_documents, load_qa
from .pipeline import RagEvaluator
from .report import render

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the offline RAG evaluation harness.")
    parser.add_argument(
        "dataset_dir",
        nargs="?",
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing corpus.jsonl and qa.jsonl (defaults to bundled data).",
    )
    parser.add_argument("-k", type=int, default=3, help="Number of documents to retrieve.")
    args = parser.parse_args(argv)

    data_dir = Path(args.dataset_dir)
    documents = load_documents(data_dir / "corpus.jsonl")
    qa = load_qa(data_dir / "qa.jsonl")
    report = RagEvaluator(documents, qa, k=args.k).run()
    print(render(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
