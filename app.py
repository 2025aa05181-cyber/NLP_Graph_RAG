"""Flask server for the Group 109 Books & Fiction Lore Graph RAG demo."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj
from threading import Lock
from uuid import uuid4
import os

from flask import Flask, abort, jsonify, render_template, request

from indexing import ingest
from ingestion import SUPPORTED
from models import ChatModel, Embedder
from retrieval import answer_question
from settings import CORPUS, DATA_DIR, ROOT
from store import Store

EXAMPLE = "Which character connects the White Rabbit in Wonderland to the Red Queen in the Looking-Glass, and how?"
MAX_BYTES = 25 * 1024 * 1024


def create_app(directory=DATA_DIR):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024
    store = Store(directory / "rag.sqlite3")
    embedder = Embedder(directory / "models")
    model = ChatModel()
    jobs = {}
    jobs_lock = Lock()
    executor = ThreadPoolExecutor(max_workers=1)

    def index_batch(job, files):
        def update(message):
            with jobs_lock:
                jobs[job]["message"] = message

        for filename, data in files:
            try:
                result = ingest(store, embedder, model, filename, data, update)
            except Exception as exc:
                app.logger.exception("Indexing failed for %s", filename)
                result = {"file": filename, "status": "error", "message": str(exc)}
            with jobs_lock:
                jobs[job]["files"].append(result)
        with jobs_lock:
            jobs[job].update(status="done", message="Ingestion finished")

    def submit(files):
        with jobs_lock:
            if any(job["status"] == "running" for job in jobs.values()):
                return jsonify(error="An ingestion is already running."), 409
            if len(jobs) >= 15:
                del jobs[next(iter(jobs))]
            job = uuid4().hex
            jobs[job] = {"status": "running", "message": "Starting ingestion", "files": []}
            executor.submit(index_batch, job, files)
        return jsonify(job=job), 202

    @app.get("/")
    def home():
        return render_template("index.html", example=EXAMPLE, model=model.name)

    @app.post("/api/ingest")
    def upload():
        uploads = request.files.getlist("files")
        if not 1 <= len(uploads) <= 16:
            return jsonify(error="Choose 1 to 16 files."), 400
        files = []
        for upload in uploads:
            name = Path(upload.filename.replace("\\", "/")).name if upload.filename else ""
            data = upload.read(MAX_BYTES + 1)
            if Path(name).suffix.lower() not in SUPPORTED or not 0 < len(data) <= MAX_BYTES:
                return jsonify(error=f"{name}: choose a supported file between 1 byte and 25 MiB."), 400
            files.append((name, data))
        return submit(files)

    @app.post("/api/ingest/corpus")
    def index_sample():
        return submit([(name, (ROOT / "data" / name).read_bytes()) for name in CORPUS])

    @app.get("/api/jobs/<job>")
    def progress(job):
        with jobs_lock:
            if job not in jobs:
                abort(404)
            return jsonify(jobs[job])

    @app.get("/api/stats")
    def stats():
        response = jsonify(store.stats())
        if request.args.get("download") == "1":
            response.headers["Content-Disposition"] = 'attachment; filename="graph-statistics.json"'
        return response

    @app.post("/api/query")
    def query():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="A JSON object with a question is required."), 400
        question = body.get("question")
        mode = body.get("mode", "compare")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 600:
            return jsonify(error="Enter a question up to 600 characters."), 400
        if mode not in ("compare", "vector", "graph"):
            return jsonify(error="Choose compare, vector, or graph."), 400
        try:
            return jsonify(answer_question(store, embedder, model, question.strip(), mode))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            app.logger.exception("Retrieval failed")
            return jsonify(error="Retrieval failed. Check the server log and embedding model availability."), 500

    return app


def install_demo(directory):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "rag.sqlite3"
    if destination.exists():
        raise FileExistsError("The index already exists. Start without --demo or set RAG_DATA_DIR to a new directory.")
    with (ROOT / "data" / "demo.sqlite3").open("rb") as source:
        with destination.open("xb") as output:
            try:
                copyfileobj(source, output)
            except OSError:
                output.close()
                destination.unlink(missing_ok=True)
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Start with the preindexed Alice corpus in an empty data directory.")
    options = parser.parse_args()
    if options.demo:
        try:
            install_demo(DATA_DIR)
        except OSError as exc:
            parser.error(str(exc))
    create_app().run(host="127.0.0.1", port=int(os.getenv("RAG_PORT", "8000")))
