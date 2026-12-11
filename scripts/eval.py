"""Measure how often search finds the right passage, so changes can be compared.

    python scripts/eval.py                  # sample documents + data/eval/sample_questions.jsonl
    python scripts/eval.py --compare        # vector only vs hybrid vs hybrid + reranker
    python scripts/eval.py --docs ~/Documents/reports --questions my_questions.jsonl

Documents are indexed into a temporary folder, so your own index is never touched.
Questions are JSON lines: {"question": ..., "expected_file": ..., "expected_text": ...}.
"expected_text" is a short piece of text that the right passage contains.

Reports, per setup:
  found@k  share of questions whose right passage is among the top k
  MRR      mean of 1 / rank of the right passage (1.0 means always first)
  ms/q     search time per question (embedding + search + reranking)
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, get_settings  # noqa: E402
from app.evaluation import evaluate, load_questions  # noqa: E402
from app.loaders import SUPPORTED_EXTENSIONS  # noqa: E402
from app.ollama import OllamaClient, OllamaError  # noqa: E402
from app.rerank import make_reranker  # noqa: E402
from app.store import DocumentStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", default=str(BASE_DIR / "data" / "samples"), help="folder of documents to index")
    parser.add_argument("--questions", default=str(BASE_DIR / "data" / "eval" / "sample_questions.jsonl"))
    parser.add_argument("-k", "--top-k", type=int, default=None, help="passages per question (default RAG_TOP_K)")
    parser.add_argument("--compare", action="store_true", help="compare vector only, hybrid and hybrid + reranker")
    parser.add_argument("--show-misses", action="store_true", help="list the questions that were not found")
    args = parser.parse_args(argv)

    questions = load_questions(Path(args.questions))
    files = sorted(p for p in Path(args.docs).rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not questions or not files:
        print("Need at least one question and one supported document.")
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        settings = replace(get_settings(), data_dir=Path(tmp) / "data", db_dir=Path(tmp) / "db")
        top_k = args.top_k or settings.top_k
        llm = OllamaClient(settings)
        base = DocumentStore(settings, llm, reranker=None)
        print(f"Indexing {len(files)} files with {settings.embed_model} ...")
        try:
            for path in files:
                base.add_document(path.name, path.read_bytes())
        except OllamaError as exc:
            print(f"Stopped: {exc}")
            return 2

        setups = [("current settings", settings, make_reranker(settings))]
        if args.compare:
            reranker = make_reranker(settings)
            setups = [
                ("vector only", replace(settings, hybrid_search=False), None),
                ("hybrid (BM25 + vector)", replace(settings, hybrid_search=True), None),
            ]
            if reranker:
                setups.append(("hybrid + reranker", replace(settings, hybrid_search=True), reranker))
            else:
                print("Reranker not available (install requirements-rerank.txt); skipping that setup.")

        print(f"\n{len(questions)} questions, top {top_k} passages each\n")
        print(f"{'setup':<26}{'found@k':>9}{'MRR':>7}{'ms/q':>8}")
        results = []
        try:
            for name, setup_settings, reranker in setups:
                store = DocumentStore(setup_settings, llm, client=base.client, reranker=reranker)
                if reranker:
                    store.search(questions[0].question, top_k)  # load the model before timing
                result = evaluate(store, questions, top_k, name)
                results.append(result)
                print(f"{name:<26}{result.hit_rate:>9.0%}{result.mrr:>7.2f}{result.ms_per_question:>8.0f}")
        except OllamaError as exc:
            print(f"Stopped: {exc}")
            return 2

        if args.show_misses:
            for result in results:
                if result.misses:
                    print(f"\nNot found with {result.name}:")
                    for question in result.misses:
                        print(f"  - {question}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
