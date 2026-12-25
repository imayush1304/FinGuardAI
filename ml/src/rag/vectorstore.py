"""Pluggable Vector Store: FAISS + Sentence-Transformers with honest offline TF-IDF/NumPy fallback.

When `faiss-cpu` and `sentence-transformers` are installed and online, automatically uses
FAISS IndexFlatIP + MiniLM embeddings. Otherwise runs dense/sparse L2-normalized cosine
similarity via scikit-learn + NumPy with the exact same metadata-filtered interface.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .chunker import TextChunk
from .loader import VECTOR_STORE_DIR

try:
    import faiss  # type: ignore
    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False


class PolicyVectorStore:
    """Metadata-filtered vector store supporting add, search, delete, save & load."""

    def __init__(self, embedding_backend: str = "auto") -> None:
        self.chunks: list[TextChunk] = []
        self.embeddings: np.ndarray | None = None
        self.embedding_backend: str = embedding_backend
        self.index_backend: str = "faiss_flat_ip" if HAS_FAISS else "numpy_cosine_exact"
        self._vectorizer: TfidfVectorizer | None = None
        self._st_model: Any = None
        self._faiss_index: Any = None

    def _init_embedder(self, texts: list[str]) -> np.ndarray:
        if self.embedding_backend in ("auto", "sentence_transformers"):
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                self.embedding_backend = "sentence_transformers"
                return np.asarray(vecs, dtype=np.float32)
            except Exception:
                if self.embedding_backend == "sentence_transformers":
                    raise
                # Honest fallback to local TF-IDF n-gram cosine vectors
                self.embedding_backend = "tfidf_ngram_cosine"

        # TF-IDF (1-2 grams) with sublinear TF + L2 norm produces strong legal/policy retrieval
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
            max_features=8000,
        )
        mat = self._vectorizer.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return np.divide(mat, np.maximum(norms, 1e-12))

    def _encode_queries(self, texts: list[str]) -> np.ndarray:
        if self._st_model is not None:
            vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)
        if self._vectorizer is None:
            raise RuntimeError("Vector store is not fitted yet.")
        mat = self._vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return np.divide(mat, np.maximum(norms, 1e-12))

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self.embeddings = None
            self._faiss_index = None
            return
        texts = [f"{c.metadata.get('title', '')} {c.section_title}\n{c.content}" for c in self.chunks]
        self.embeddings = self._init_embedder(texts)
        if HAS_FAISS and self.embeddings is not None:
            idx = faiss.IndexFlatIP(self.embeddings.shape[1])
            idx.add(self.embeddings)
            self._faiss_index = idx
            self.index_backend = "faiss_flat_ip"
        else:
            self._faiss_index = None
            self.index_backend = "numpy_cosine_exact"

    def build(self, chunks: list[TextChunk]) -> None:
        self.chunks = list(chunks)
        self._rebuild_index()

    def add_chunks(self, new_chunks: list[TextChunk]) -> None:
        existing_ids = {c.chunk_id for c in self.chunks}
        added = [c for c in new_chunks if c.chunk_id not in existing_ids]
        if added:
            self.chunks.extend(added)
            self._rebuild_index()

    def delete_by_doc_id(self, doc_id: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        removed = before - len(self.chunks)
        if removed > 0:
            self._rebuild_index()
        return removed

    def _matches_filters(self, chunk: TextChunk, filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        for key, val in filters.items():
            if val is None or val == "":
                continue
            chunk_val = chunk.metadata.get(key)
            if isinstance(chunk_val, str) and isinstance(val, str):
                if chunk_val.lower() != val.lower():
                    return False
            elif chunk_val != val:
                return False
        return True

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.chunks or self.embeddings is None or not query.strip():
            return []
        q_vec = self._encode_queries([query])[0]

        if self._faiss_index is not None:
            raw_scores, raw_indices = self._faiss_index.search(q_vec.reshape(1, -1), len(self.chunks))
            order = list(zip(raw_indices[0].tolist(), raw_scores[0].tolist()))
        else:
            scores = self.embeddings @ q_vec
            idxs = np.argsort(scores)[::-1]
            order = [(int(i), float(scores[i])) for i in idxs]

        hits: list[dict[str, Any]] = []
        for idx, score in order:
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if not self._matches_filters(chunk, filters):
                continue
            hits.append({
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "title": chunk.metadata.get("title", ""),
                "source_filename": chunk.metadata.get("source_filename", ""),
                "section_title": chunk.section_title,
                "page_number": chunk.page_number,
                "score": round(max(0.0, float(score)), 5),
                "content": chunk.content,
                "metadata": chunk.metadata,
            })
            if len(hits) >= top_k:
                break
        return hits

    def stats(self) -> dict[str, Any]:
        doc_ids = sorted({c.doc_id for c in self.chunks})
        return {
            "document_count": len(doc_ids),
            "chunk_count": len(self.chunks),
            "embedding_backend": self.embedding_backend,
            "index_backend": self.index_backend,
            "embedding_dim": int(self.embeddings.shape[1]) if self.embeddings is not None else 0,
        }

    def save(self, directory: Path = VECTOR_STORE_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": self.chunks,
            "embedding_backend": self.embedding_backend,
            "index_backend": self.index_backend,
            "vectorizer": self._vectorizer,
        }
        with (directory / "store.pkl").open("wb") as f:
            pickle.dump(payload, f)
        if self.embeddings is not None:
            np.save(directory / "embeddings.npy", self.embeddings)
        if self._faiss_index is not None and HAS_FAISS:
            faiss.write_index(self._faiss_index, str(directory / "policy.faiss"))
        (directory / "stats.json").write_text(json.dumps(self.stats(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = VECTOR_STORE_DIR) -> "PolicyVectorStore":
        with (directory / "store.pkl").open("rb") as f:
            payload = pickle.load(f)
        store = cls(embedding_backend=payload["embedding_backend"])
        store.chunks = payload["chunks"]
        store._vectorizer = payload["vectorizer"]
        emb_path = directory / "embeddings.npy"
        if emb_path.exists():
            store.embeddings = np.load(emb_path)
        faiss_path = directory / "policy.faiss"
        if HAS_FAISS and faiss_path.exists():
            store._faiss_index = faiss.read_index(str(faiss_path))
            store.index_backend = "faiss_flat_ip"
        else:
            store.index_backend = "numpy_cosine_exact"
        return store
