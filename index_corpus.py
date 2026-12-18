"""Index the bundled Alice corpus without keeping a browser tab open."""

import argparse
from pathlib import Path

from indexing import ingest
from models import ChatModel, Embedder, ModelError
from settings import CORPUS, DATA_DIR, ROOT
from store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Files to index. Defaults to the bundled Alice corpus.")
    args = parser.parse_args()
    store = Store(DATA_DIR / "rag.sqlite3")
    embedder, model = Embedder(DATA_DIR / "models"), ChatModel()
    files = args.files or [ROOT / "data" / name for name in CORPUS]
    failures = []
    for path in files:
        try:
            print(ingest(store, embedder, model, path.name, path.read_bytes(), lambda msg: print(msg, flush=True)))
        except (OSError, ValueError, ModelError) as exc:
            failures.append(path.name)
            print(f"{path.name}: {exc}", flush=True)
    if failures:
        parser.exit(1, f"Files requiring a retry: {', '.join(failures)}\n")


if __name__ == "__main__":
    main()
