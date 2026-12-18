# Fiction Lore · Group 109

This Flask app compares dense vector retrieval with Graph RAG over Lewis Carroll’s Alice books. Its bundled demo includes two PDFs, UTF-8 text, and a scanned chess page. The same upload flow accepts other Books & Fiction Lore sources.

## Submission files

- [Part A source ZIP](Group109_Graph_RAG_Source.zip)
- [Part A Task A report](Group109_Part_A_Task_A_Report.pdf)
- [Part A Task B enhancement plan](Group109_Part_A_Task_B_Enhancement_Plan.pdf)
- [Part B literature review](Group109_Part_B_Literature_Review.pdf)

## Run on Windows, macOS, or Linux

Install **64-bit Python 3.11 or 3.12** and start [Ollama](https://ollama.com/download). The commands below run from this project folder. Use your usual Python command. On Windows, `py -3.12` also works for the first command if `python` is missing.

| Step | macOS or Linux | Windows PowerShell |
|---|---|---|
| Create a virtual environment | `python3 -m venv .venv` | `python -m venv .venv` |
| Install dependencies | `.venv/bin/python -m pip install -r requirements.txt` | `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` |
| Fetch the local LLM | `ollama pull qwen2.5:3b` | `ollama pull qwen2.5:3b` |
| First launch with preindexed corpus | `.venv/bin/python app.py --demo` | `.\.venv\Scripts\python.exe app.py --demo` |
| Subsequent launches | `.venv/bin/python app.py` | `.\.venv\Scripts\python.exe app.py` |

Open **http://127.0.0.1:8000**, keep **Compare** selected, and run the prefilled question. The first query downloads the CPU embedding model. The demo database includes dense embeddings for the complete corpus and a small reviewed graph for the sample questions. The local LLM generates fresh answers. Download the comparison as Markdown and graph statistics as JSON.

Python’s SQLite build must allow loadable extensions. If it does not, use the official 64-bit Python distribution or a Conda Python environment. On Linux, OpenCV may require your distribution’s `libGL` and GLib system packages if importing `cv2` reports a missing shared library. Installation and the first model downloads need internet access. Local Ollama can run offline afterwards. If port 8000 is occupied, set `RAG_PORT` in `.env`.

### Start with an empty index and ingest source files

To keep the prebuilt demo and a full extraction run side by side, copy `.env.example` to `.env` and set `RAG_DATA_DIR=instance-full`. Start with `python app.py`. Use **Index Alice corpus**, or select all four source files in `data/` and choose **Index files**. Indexing calls the LLM for each chunk and may take several minutes or longer on CPU. The page shows progress by file and chunk. A completed file commits its chunks, vectors, and assertions together. Identical uploads are skipped by SHA-256, so interrupted jobs can be retried.

For unattended ingestion, run `python index_corpus.py` using the environment’s Python executable. Optional positional arguments specify individual files. Run the web app against the same `RAG_DATA_DIR`.

### Use a different model endpoint

Copy `.env.example` to `.env`. The default settings use local Ollama. For a shared or hosted OpenAI-compatible server, set `RAG_PROVIDER=openai`, `RAG_BASE_URL` to its API root including `/v1`, `RAG_MODEL`, and `RAG_API_KEY` if the provider requires one. The server must support chat completions with JSON-object mode. A hosted endpoint receives the text submitted in extraction and evidence sent for answers. The app binds to loopback. Every teammate runs their own copy.

## Sample questions

- Which character connects the White Rabbit in Wonderland to the Red Queen in the Looking-Glass, and how?
- Which resident of Wonderland gives Alice directions to the March Hare, and which chess piece does Alice play in the Looking-Glass?
- Who claims to rescue Alice in the Looking-Glass?
- What is Alice’s street address? Use this to check the app’s handling of missing evidence.
- Who replied, “IT DOES THE BOOTS AND SHOES”? Graph RAG gives exact phrase matches priority and cites the Gryphon’s reply in `wonderland.pdf`.

For a quote lookup, both modes embed the phrase itself. Graph RAG also looks for that phrase in indexed passages and prioritizes exact matches. For speaker questions, each mode generates an answer only when its retrieved passages contain the phrase.

## Source manifest and recreation

| Input | Source and preparation |
|---|---|
| `wonderland.pdf` | Lewis Carroll, *Alice’s Adventures in Wonderland*. Full 69-page Project Gutenberg PDF mirrored by [GWDG](https://ftp.gwdg.de/pub/misc/gutenberg/1/11/11-pdf.pdf). |
| `nursery-alice-chapter-ix.pdf` | Carroll, *The Nursery “Alice”*, Chapter IX, “The Cheshire-Cat.” One-page PDF typeset from the [Project Gutenberg transcription](https://www.gutenberg.org/cache/epub/55040/pg55040.txt). The script removes illustration placeholders and plain-text emphasis markers. |
| `looking-glass.txt` | Carroll, *Through the Looking-Glass*. UTF-8 [Project Gutenberg transcription](https://www.gutenberg.org/cache/epub/12/pg12.txt). |
| `looking-glass-chess.png` | Chess endgame diagram and move list. PDF page 7 rendered at 3× from the [Duke University Libraries 1872 scan](https://commons.wikimedia.org/wiki/File:Through_the_Looking-Glass,_and_What_Alice_Found_There_(IA_throughlookinggl01carr).pdf). |

This eBook is for the use of anyone anywhere in the United States and most other parts of the world at no cost and with almost no restrictions whatsoever. You may copy it, give it away or re-use it under the terms of the [Project Gutenberg License](https://www.gutenberg.org/policy/license.html) included with the eBook or online.

The files are included. To recreate them, install `reportlab` in the environment and run `python recreate_corpus.py`. Source editions can be updated upstream. To rebuild a separate preindexed demo from the reviewed assertions, use `python build_demo.py data/rebuilt-demo.sqlite3`.

## Implementation

- `ingestion.py` extracts PDF text, runs local OCR on scanned pages and images, and splits the corpus into sentence-aware overlapping word windows with provenance.
- `models.py` supplies CPU-only BGE-small embeddings and the model API. `extraction.py` defines the extraction prompt and checks the model output against the passage.
- `store.py` stores chunks, cosine vectors in SQLite + sqlite-vec, and evidence-backed assertions. NetworkX reconstructs a directed multigraph from committed assertions.
- `retrieval.py` compares the five nearest vector chunks against a five-chunk graph-assisted context. The graph traversal shows original triple direction and cited source text. Retrieval times shown in the UI exclude the shared query-embedding and LLM generation times.
- `app.py` serves the web interface and the ingestion, querying, and graph statistics endpoints.

The graph can only bridge entities the index resolves to a shared ID. Inspect quotes and full excerpts when the answer or a relationship looks questionable. The reviewed demo graph has intentionally limited coverage. The full index can extract more candidates, including errors from ambiguous names, pronouns, and noisy OCR.
