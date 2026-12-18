"""Index one document at a time so interrupted runs can resume by file hash."""

from hashlib import sha256

from extraction import extract
from ingestion import chunks, read_pages


def ingest(store, embedder, model, filename, data, update=lambda message: None):
    digest = sha256(data).hexdigest()
    if store.known(digest):
        return {"file": filename, "status": "already indexed"}
    update(f"Parsing {filename}")
    passages = chunks(filename, read_pages(filename, data))
    update(f"Embedding {len(passages)} chunks from {filename}")
    vectors = embedder.encode([chunk["text"] for chunk in passages])
    assertions = []
    for number, chunk in enumerate(passages, 1):
        update(f"{filename} · extracting relationships {number}/{len(passages)}")
        assertions.append(extract(model, chunk))
    if not store.commit(filename, digest, passages, vectors, assertions):
        return {"file": filename, "status": "already indexed"}
    return {
        "file": filename, "status": "indexed", "chunks": len(passages),
        "supported_assertions": sum(map(len, assertions)),
    }
