"""Portable local embeddings and a configurable JSON-speaking chat model."""

import json
import os
from pathlib import Path
from threading import Lock

from fastembed import TextEmbedding
import requests
from sqlite_vec import serialize_float32

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384


class ModelError(RuntimeError):
    pass


class Embedder:
    def __init__(self, cache):
        self.cache = Path(cache)
        self.model = None
        self.lock = Lock()

    def encode(self, passages, query=False):
        with self.lock:
            if self.model is None:
                self.model = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(self.cache), threads=2)
        vectors = self.model.query_embed(passages) if query else self.model.passage_embed(passages)
        return [serialize_float32(vector) for vector in vectors]


class ChatModel:
    def __init__(self):
        self.provider = os.getenv("RAG_PROVIDER", "ollama").lower()
        default_root = "http://127.0.0.1:11434" if self.provider == "ollama" else ""
        self.url = os.getenv("RAG_BASE_URL", default_root).rstrip("/")
        self.name = os.getenv("RAG_MODEL", "qwen2.5:3b")
        self.key = os.getenv("RAG_API_KEY", "")
        self.timeout = float(os.getenv("RAG_TIMEOUT", "180"))
        if self.provider not in {"ollama", "openai"} or not self.url:
            raise ValueError("Set RAG_PROVIDER and RAG_BASE_URL in .env.")

    def complete(self, system, payload, schema, max_tokens):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            if self.provider == "ollama":
                response = requests.post(
                    self.url + "/api/chat", headers=headers, timeout=self.timeout,
                    json={"model": self.name, "stream": False, "format": schema, "messages": messages,
                          "options": {"temperature": 0, "num_ctx": 8192, "num_predict": max_tokens}},
                )
                response.raise_for_status()
                content = response.json()["message"]["content"]
            else:
                response = requests.post(
                    self.url + "/chat/completions", headers=headers, timeout=self.timeout,
                    json={"model": self.name, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                          "response_format": {"type": "json_object"}},
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
            result = json.loads(content)
            if not isinstance(result, dict):
                raise ValueError("Expected a JSON object.")
            return result
        except requests.HTTPError as exc:
            raise ModelError(f"{self.provider} returned HTTP {response.status_code} for model {self.name}.") from exc
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ModelError(f"Could not get valid JSON from {self.provider} / {self.name}. Check .env and model availability.") from exc
