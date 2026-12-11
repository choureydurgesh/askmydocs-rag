"""Ask a question about the indexed documents from the terminal.

    python scripts/ask.py "What is the remote work policy?"
    python scripts/ask.py --sources-only "What is the remote work policy?"   # show retrieved chunks, skip the LLM
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.ollama import OllamaClient, OllamaError  # noqa: E402
from app.rag import RagService  # noqa: E402
from app.store import DocumentStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="+")
    parser.add_argument("--sources-only", action="store_true", help="only print the retrieved chunks")
    parser.add_argument("-k", "--top-k", type=int, default=None)
    args = parser.parse_args(argv)
    question = " ".join(args.question)

    settings = get_settings()
    llm = OllamaClient(settings)
    rag = RagService(settings, DocumentStore(settings, llm), llm)
    try:
        if args.sources_only:
            hits = rag.retrieve(question, [], None, args.top_k)
        else:
            hits, stream = rag.answer_stream(question, top_k=args.top_k)
            print("\nANSWER:\n")
            for piece in stream:
                print(piece, end="", flush=True)
            print()
    except OllamaError as exc:
        print(exc)
        return 2

    print("\nSOURCES:")
    for number, hit in enumerate(hits, start=1):
        where = f", {hit.location}" if hit.location else ""
        print(f"[{number}] {hit.filename}{where}  (score {hit.score})")
        if args.sources_only:
            print("    " + hit.text.replace("\n", "\n    ") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
