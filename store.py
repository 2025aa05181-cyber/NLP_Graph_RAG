"""SQLite transaction boundary for documents, vector embeddings, and triple evidence."""

from contextlib import contextmanager
import sqlite3

import networkx as nx
import sqlite_vec

from models import DIMENSIONS

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE, name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id),
    location TEXT NOT NULL, text TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS vectors USING vec0(embedding float[{DIMENSIONS}] distance_metric=cosine);
CREATE TABLE IF NOT EXISTS assertions (
    source TEXT NOT NULL, predicate TEXT NOT NULL, target TEXT NOT NULL,
    subject_label TEXT NOT NULL, object_label TEXT NOT NULL, quote TEXT NOT NULL,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id),
    PRIMARY KEY (source, predicate, target, chunk_id)
);
"""


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            db.enable_load_extension(True)
            sqlite_vec.load(db)
            db.enable_load_extension(False)
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def known(self, digest):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM documents WHERE sha256=?", (digest,)).fetchone() is not None

    def commit(self, name, digest, passages, embeddings, triples):
        with self.connect() as db:
            inserted = db.execute("INSERT OR IGNORE INTO documents (name, sha256) VALUES (?,?)", (name, digest))
            if not inserted.rowcount:
                return False
            doc_id = inserted.lastrowid
            for chunk, vector, assertions in zip(passages, embeddings, triples, strict=True):
                chunk_id = db.execute(
                    "INSERT INTO chunks (document_id, location, text) VALUES (?,?,?)",
                    (doc_id, chunk["location"], chunk["text"]),
                ).lastrowid
                db.execute("INSERT INTO vectors (rowid, embedding) VALUES (?,?)", (chunk_id, vector))
                db.executemany("INSERT OR IGNORE INTO assertions VALUES (?,?,?,?,?,?,?)", [
                    (*assertion, chunk_id) for assertion in assertions
                ])
        return True

    @staticmethod
    def find(db, vector, count):
        matches = db.execute(
            "SELECT rowid, distance FROM vectors WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (vector, count),
        )
        return {row["rowid"]: 1.0 - row["distance"] for row in matches}

    @staticmethod
    def graph(db):
        graph = nx.MultiDiGraph()
        sql = """SELECT a.*, c.document_id FROM assertions a JOIN chunks c ON c.id=a.chunk_id
                 ORDER BY a.chunk_id, a.source, a.predicate, a.target"""
        for row in db.execute(sql):
            start, relation, end = row["source"], row["predicate"], row["target"]
            graph.add_node(start, label=graph.nodes.get(start, {}).get("label", row["subject_label"]))
            graph.add_node(end, label=graph.nodes.get(end, {}).get("label", row["object_label"]))
            if not graph.has_edge(start, end, relation):
                graph.add_edge(start, end, relation, evidence=[])
            graph[start][end][relation]["evidence"].append({
                "id": row["chunk_id"], "doc": row["document_id"], "quote": row["quote"],
            })
        return graph

    @staticmethod
    def passages(db, ids):
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        sql = f"""SELECT c.id, c.location, c.text, d.name AS filename
                  FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id IN ({placeholders})"""
        found = {row["id"]: dict(row) for row in db.execute(sql, list(ids))}
        return [found[key] for key in ids]

    def stats(self):
        with self.connect() as db:
            db.execute("BEGIN")
            graph = self.graph(db)
            documents = db.execute("""SELECT d.name, count(c.id) AS chunks FROM documents d
                                      JOIN chunks c ON d.id=c.document_id GROUP BY d.id ORDER BY d.id""")
            result = {
                "documents": [dict(row) for row in documents],
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
                "top_entities": [
                    {"entity": graph.nodes[node]["label"], "degree": degree}
                    for node, degree in sorted(graph.degree, key=lambda pair: (-pair[1], pair[0]))[:10]
                ],
            }
        result["chunks"] = sum(doc["chunks"] for doc in result["documents"])
        return result
