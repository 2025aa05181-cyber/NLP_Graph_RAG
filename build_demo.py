"""Rebuild the quick-start index from all vectors and reviewed source assertions.

The demo annotations are intentionally small and inspectable. Live indexing uses
automatic extraction on every chunk via index_corpus.py and the web upload form.
"""

import argparse
from hashlib import sha256
from pathlib import Path

from extraction import entity_id, normalize
from ingestion import chunks, read_pages
from models import Embedder
from settings import CORPUS, DATA_DIR, ROOT
from store import Store

REVIEWED = {
    "wonderland.pdf": [
        (2, "Alice", "follows", "White Rabbit",
         "she ran across the field after it, and fortunately was just in time to see it pop down a large rabbit-hole under the hedge. In another moment down went Alice after it"),
        (36, "White Rabbit", "mistakes_for_Mary_Ann", "Alice",
         "Very soon the Rabbit noticed Alice, as she went hunting about, and called out to her in an angry tone, 'Why, Mary Ann"),
        (101, "Alice", "recognizes", "Cheshire Cat",
         "It's the Cheshire Cat: now I shall have somebody to talk to."),
    ],
    "looking-glass.txt": [
        (14, "Alice", "spots", "Red Queen", "Here are the Red King and the Red Queen,” Alice said"),
        (29, "Alice", "encounters", "Red Queen", "Alice looked round eagerly, and found that it was the Red Queen."),
        (92, "Alice", "speaks_with", "Humpty Dumpty", "Humpty Dumpty said, looking at her for the first time, “but tell me your name and your business.” “My _name_ is Alice"),
        (124, "White Knight", "claims_to_rescue", "Alice", "“Yes, but then _I_ came and rescued her!” the White Knight replied."),
    ],
    "nursery-alice-chapter-ix.pdf": [
        (1, "Alice", "sees", "Cheshire Cat", "when she saw the Cheshire-Cat, perched up in a tree, over her head."),
        (2, "Cheshire Cat", "gives_Alice_directions_to", "March Hare", "the Cheshire-Cat told her which way she ought to go, if she wanted to visit the Hatter, and which way to go, to visit the March Hare."),
        (2, "Alice", "sets_off_to_visit", "March Hare", "So Alice set off, to visit the March Hare."),
    ],
    "looking-glass-chess.png": [
        (1, "Alice", "plays_as", "White Pawn", "White Pawn (Alice) to play, and win in eleven moves."),
        (2, "Alice", "becomes", "Queen", "Alice becomes Queen"),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    if args.database.exists():
        parser.error("Choose a new output database path.")
    store = Store(args.database)
    embedder = Embedder(DATA_DIR / "models")
    for filename in CORPUS:
        data = (ROOT / "data" / filename).read_bytes()
        passages = chunks(filename, read_pages(filename, data))
        assertions = [[] for _ in passages]
        for number, subject, predicate, obj, quote in REVIEWED[filename]:
            expected = normalize(quote)
            if number > len(passages) or expected not in normalize(passages[number - 1]["text"]):
                # Some platform OCR builds shift tokens or chunk boundaries slightly.
                number = next((i for i, chunk in enumerate(passages, 1)
                               if expected in normalize(chunk["text"])), None)
            if number is None:
                raise ValueError(f"Reviewed evidence missing from {filename}: {quote}")
            assertions[number - 1].append((entity_id(subject), predicate.lower(), entity_id(obj), subject, obj, quote))
        vectors = embedder.encode([chunk["text"] for chunk in passages])
        store.commit(filename, sha256(data).hexdigest(), passages, vectors, assertions)
    print(store.stats(), flush=True)


if __name__ == "__main__":
    main()
