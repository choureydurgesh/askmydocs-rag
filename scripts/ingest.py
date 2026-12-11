"""Add documents from a folder to the index, or rebuild the index from earlier uploads.

    python scripts/ingest.py                    # ingest data/samples
    python scripts/ingest.py path/to/folder     # ingest every supported file in a folder (recursively)
    python scripts/ingest.py --reindex          # re-embed everything in data/uploads (e.g. after changing models)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, get_settings  # noqa: E402
from app.loaders import SUPPORTED_EXTENSIONS  # noqa: E402
from app.ollama import OllamaClient, OllamaError  # noqa: E402
from app.store import DocumentStore  # noqa: E402


def find_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=str(BASE_DIR / "data" / "samples"))
    parser.add_argument("--reindex", action="store_true", help="re-ingest the originals in data/uploads")
    args = parser.parse_args(argv)

    settings = get_settings()
    store = DocumentStore(settings, OllamaClient(settings), reranker=None)
    folder = settings.uploads_dir if args.reindex else Path(args.folder)
    files = find_files(folder)
    if not files:
        print(f"No supported files found in {folder}")
        return 1

    failures = 0
    for path in files:
        try:
            info = store.add_document(path.name, path.read_bytes())
            print(f"{info.status:>9}  {info.filename}  ({info.chunks} chunks)")
        except OllamaError as exc:
            print(f"Stopped: {exc}")
            return 2
        except Exception as exc:  # keep going with the other files
            failures += 1
            print(f"   failed  {path.name}: {exc}")
    print(f"\n{len(store.list_documents())} documents, {store.count_chunks()} chunks in the index.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
