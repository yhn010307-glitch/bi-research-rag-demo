"""RAGFlow-aligned embedding and unified search-index construction."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from ..config import EmbeddingConfig, IndexConfig, get_config
from .data_preparation import Chunk
from .ragflow_search_engine import RAGFlowEngineSpec, RAGFlowIndexView, RAGFlowSearchEngine

logger = logging.getLogger(__name__)


def _normalize(values) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


class _SentenceTransformerEmbeddings(Embeddings):
    """Use distinct document/query paths and RAGFlow title-vector blending."""

    def __init__(self, st_model: SentenceTransformer, batch_size: int = 32):
        self._model = st_model
        if batch_size <= 0:
            raise ValueError("embedding batch_size must be greater than zero")
        self._batch_size = batch_size

    def _encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        method = getattr(self._model, "encode_document", None) or self._model.encode
        return _normalize(method(list(texts), batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode_documents(texts).tolist()

    def embed_documents_with_titles(self, texts: Sequence[str], titles: Sequence[str], *, title_weight: float) -> List[List[float]]:
        content_vectors = self._encode_documents(texts)
        if title_weight <= 0 or not any(title.strip() for title in titles):
            return content_vectors.tolist()
        unique_titles = list(dict.fromkeys(title.strip() for title in titles))
        title_matrix = self._encode_documents(unique_titles)
        title_lookup = {title: title_matrix[index] for index, title in enumerate(unique_titles)}
        blended = [
            (1.0 - title_weight) * content + title_weight * title_lookup[title.strip()]
            for content, title in zip(content_vectors, titles)
        ]
        return _normalize(np.asarray(blended, dtype=np.float32)).tolist()

    def embed_query(self, text: str) -> List[float]:
        method = getattr(self._model, "encode_query", None) or self._model.encode
        vector = method(text, normalize_embeddings=True, convert_to_numpy=True)
        return _normalize(np.asarray(vector, dtype=np.float32))[0].tolist()

    def __call__(self, text: str) -> List[float]:
        return self.embed_query(text)


class IndexConstructionModule:
    """Build one unified dense/full-text/metadata engine and expose typed views."""

    INDEX_TYPES = ("abstract_keywords", "paragraph", "section")

    def __init__(self, model_name: Optional[str] = None, index_save_path: Optional[str] = None, embedding_config: Optional[EmbeddingConfig] = None, index_config: Optional[IndexConfig] = None):
        config = get_config()
        self.embedding_config = embedding_config or config.embedding
        self.index_config = index_config or config.index
        if model_name:
            self.embedding_config.hf_model = model_name
        if index_save_path:
            self.index_config.index_dir = Path(index_save_path)
        self._embedding_model: Optional[Embeddings] = None
        self._engine: Optional[RAGFlowSearchEngine] = None
        self._indices: Dict[str, RAGFlowIndexView] = {}
        self._chunk_mappings: Dict[str, dict] = {}
        logger.info("RAGFlow-aligned index module initialized: model=%s revision=%s", self.embedding_config.hf_model, self.embedding_config.model_revision)

    def _local_model_path(self) -> Path:
        local_path = Path(self.embedding_config.local_model_path)
        if not local_path.is_absolute():
            local_path = Path(__file__).resolve().parents[2] / local_path
        return local_path

    def _model_fingerprint(self) -> str:
        local_path = self._local_model_path()
        hasher = hashlib.sha256()
        hasher.update(self.embedding_config.hf_model.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(self.embedding_config.model_revision.encode("utf-8"))
        for name in ("config.json", "modules.json", "sentence_bert_config.json", "tokenizer_config.json", "config_sentence_transformers.json"):
            path = local_path / name
            hasher.update(b"\0" + name.encode("utf-8") + b"\0")
            hasher.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b"missing")
        return hasher.hexdigest()

    @property
    def engine_spec(self) -> RAGFlowEngineSpec:
        return RAGFlowEngineSpec(
            embedding_id=self.embedding_config.hf_model,
            embedding_revision=self.embedding_config.model_revision,
            embedding_fingerprint=self._model_fingerprint(),
            dimension=self.embedding_config.embedding_dim,
            title_weight=self.embedding_config.title_weight,
            vector_weight=self.embedding_config.vector_weight,
            search_methods=tuple(self.embedding_config.search_methods),
            candidate_top_k=self.embedding_config.candidate_top_k,
            num_candidates=self.embedding_config.num_candidates,
        )

    @property
    def embedding_model(self) -> Embeddings:
        if self._embedding_model is None:
            local_path = self._local_model_path()
            if not local_path.exists():
                raise FileNotFoundError(f"Local knowledge-base embedding model is missing: {local_path}")
            configured_device = self.embedding_config.device.strip().lower()
            requested_device = None if configured_device == "auto" else configured_device
            st_model = SentenceTransformer(str(local_path), device=requested_device)
            actual_dimension = int(st_model.get_embedding_dimension())
            if actual_dimension != self.embedding_config.embedding_dim:
                raise ValueError("Embedding dimension configuration does not match the loaded model: " f"configured={self.embedding_config.embedding_dim}, actual={actual_dimension}")
            self._embedding_model = _SentenceTransformerEmbeddings(st_model, batch_size=self.embedding_config.batch_size)
            logger.info("Knowledge-base embedding loaded: id=%s revision=%s dimension=%s device=%s", self.embedding_config.hf_model, self.embedding_config.model_revision, actual_dimension, st_model.device)
        return self._embedding_model

    def _chunks_to_documents(self, chunks: Sequence[Chunk], index_type: str) -> List[Document]:
        documents = []
        for chunk in chunks:
            metadata = dict(chunk.metadata)
            metadata["chunk_id"] = str(metadata.get("chunk_id") or chunk.chunk_id)
            metadata["index_types"] = sorted(set(metadata.get("index_types") or []) | {index_type})
            documents.append(Document(page_content=chunk.content, metadata=metadata))
        return documents

    def _merge_chunk_documents(
        self, chunks_dict: Dict[str, List[Chunk]]
    ) -> Dict[str, Document]:
        merged: Dict[str, Document] = {}
        canonical_by_evidence: Dict[tuple, str] = {}
        for index_type in self.INDEX_TYPES:
            for document in self._chunks_to_documents(chunks_dict.get(index_type, []), index_type):
                chunk_id = str(document.metadata["chunk_id"])
                # PB5R4 exposes the same source-aligned text through paragraph
                # and section compatibility views.  Store one physical vector
                # and merge the view names, matching RAGFlow's primary chunk
                # stream instead of indexing duplicate evidence twice.
                evidence_key = (
                    "body" if index_type in {"paragraph", "section"} else index_type,
                    str(document.metadata.get("paper_id") or ""),
                    str(document.metadata.get("document_hash") or ""),
                    int(document.metadata.get("pdf_page_start") or 0),
                    int(document.metadata.get("pdf_page_end") or 0),
                    hashlib.sha256(document.page_content.encode("utf-8")).hexdigest(),
                )
                canonical_id = canonical_by_evidence.get(evidence_key)
                if canonical_id is not None:
                    existing = merged[canonical_id]
                    metadata = dict(existing.metadata)
                    metadata["index_types"] = sorted(
                        set(metadata.get("index_types") or [])
                        | set(document.metadata.get("index_types") or [])
                    )
                    metadata["compatibility_chunk_ids"] = sorted(
                        set(metadata.get("compatibility_chunk_ids") or [canonical_id])
                        | {chunk_id}
                    )
                    for key, value in document.metadata.items():
                        if key in {"chunk_id", "evidence_id", "parent_id", "chunk_type"}:
                            continue
                        if metadata.get(key) in (None, "", [], {}):
                            metadata[key] = value
                    merged[canonical_id] = Document(
                        page_content=existing.page_content,
                        metadata=metadata,
                    )
                    continue
                canonical_by_evidence[evidence_key] = chunk_id
                existing = merged.get(chunk_id)
                if existing is None:
                    merged[chunk_id] = document
                    continue
                if existing.page_content != document.page_content:
                    raise ValueError(f"Duplicate chunk_id has different content: {chunk_id}")
                metadata = dict(existing.metadata)
                metadata["index_types"] = sorted(set(metadata.get("index_types") or []) | set(document.metadata.get("index_types") or []))
                merged[chunk_id] = Document(page_content=existing.page_content, metadata=metadata)
        return merged

    def _embedding_cache_key(self, document: Document) -> str:
        identity = {
            "embedding_id": self.engine_spec.embedding_id,
            "embedding_revision": self.engine_spec.embedding_revision,
            "embedding_fingerprint": self.engine_spec.embedding_fingerprint,
            "dimension": self.engine_spec.dimension,
            "title_weight": self.engine_spec.title_weight,
            "title": str(document.metadata.get("title") or document.metadata.get("docnm_kwd") or ""),
            "content_sha256": hashlib.sha256(document.page_content.encode("utf-8")).hexdigest(),
        }
        rendered = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    def _add_documents_cached(
        self,
        engine: RAGFlowSearchEngine,
        documents: Sequence[Document],
        ids: Sequence[str],
    ) -> None:
        """Embed only cache misses, keyed by model, recipe, title and text."""
        if not documents:
            return
        prepared = [
            engine._prepare_document(document, doc_id)
            for document, doc_id in zip(documents, ids)
        ]
        keys = [self._embedding_cache_key(document) for document in prepared]
        cache_path = self.index_config.index_dir / "embedding_cache.sqlite3"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        vectors: List[Optional[np.ndarray]] = [None] * len(prepared)
        misses: List[int] = []
        with sqlite3.connect(cache_path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS embeddings ("
                "cache_key TEXT PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL)"
            )
            for index, key in enumerate(keys):
                row = connection.execute(
                    "SELECT dimension, vector FROM embeddings WHERE cache_key = ?", (key,)
                ).fetchone()
                if row is None or int(row[0]) != self.engine_spec.dimension:
                    misses.append(index)
                    continue
                candidate = np.frombuffer(row[1], dtype=np.float32).copy()
                if candidate.shape != (self.engine_spec.dimension,):
                    misses.append(index)
                    continue
                vectors[index] = candidate
            if misses:
                computed = engine._embed_documents([prepared[index] for index in misses])
                for position, vector in zip(misses, computed):
                    value = np.asarray(vector, dtype=np.float32)
                    vectors[position] = value
                    connection.execute(
                        "INSERT OR REPLACE INTO embeddings(cache_key, dimension, vector) VALUES (?, ?, ?)",
                        (keys[position], self.engine_spec.dimension, value.tobytes()),
                    )
                connection.commit()
        matrix = np.vstack([vector for vector in vectors if vector is not None])
        if matrix.shape != (len(prepared), self.engine_spec.dimension):
            raise ValueError("Embedding cache produced an incomplete vector batch")
        engine.add_documents_with_vectors(
            prepared,
            matrix,
            ids=list(ids),
            already_prepared=True,
        )

    def build_vector_index(self, chunks_dict: Dict[str, List[Chunk]]) -> Dict[str, RAGFlowIndexView]:
        merged = self._merge_chunk_documents(chunks_dict)
        if not merged:
            self._engine = None
            self._indices = {}
            return {}
        engine = RAGFlowSearchEngine(self.embedding_model, self.engine_spec)
        ordered_ids = sorted(merged)
        self._add_documents_cached(
            engine,
            [merged[doc_id] for doc_id in ordered_ids],
            ordered_ids,
        )
        self._engine = engine
        self._indices = {index_type: engine.view(index_type) for index_type in self.INDEX_TYPES if chunks_dict.get(index_type)}
        self._rebuild_chunk_mappings()
        logger.info("Unified RAGFlow index built: unique_chunks=%s views=%s vector_field=%s", engine.document_count, {name: view.document_count for name, view in self._indices.items()}, self.engine_spec.vector_field)
        return self._indices

    def upsert_chunk_groups(self, chunks_dict: Dict[str, List[Chunk]]) -> int:
        """Upsert one document's logical chunk stream without duplicate views."""
        merged = self._merge_chunk_documents(chunks_dict)
        if not merged:
            return 0
        engine = self._ensure_engine()
        ordered_ids = sorted(merged)
        self._add_documents_cached(
            engine,
            [merged[doc_id] for doc_id in ordered_ids],
            ordered_ids,
        )
        available_types = sorted(
            {
                value
                for document in engine._documents.values()
                for value in (document.metadata.get("index_types") or [])
            }
        )
        self._indices = {name: engine.view(name) for name in available_types}
        self._rebuild_chunk_mappings()
        return len(merged)

    def _ensure_engine(self) -> RAGFlowSearchEngine:
        if self._engine is None:
            self._engine = RAGFlowSearchEngine(self.embedding_model, self.engine_spec)
        return self._engine

    def add_documents(self, new_chunks: List[Chunk], index_type: str):
        if not new_chunks:
            return
        engine = self._ensure_engine()
        documents = self._chunks_to_documents(new_chunks, index_type)
        ids = [str(document.metadata["chunk_id"]) for document in documents]
        engine.add_documents(documents, ids=ids)
        self._indices = {name: engine.view(name) for name in set(self._indices) | {index_type}}
        self._rebuild_chunk_mappings()

    def upsert_chunks(self, chunks: List[Chunk], index_type: str) -> None:
        self.add_documents(chunks, index_type)

    def delete_papers(self, paper_ids: Iterable[str]) -> Dict[str, int]:
        targets: Set[str] = {str(value) for value in paper_ids if value}
        if not targets or self._engine is None:
            return {}
        before = {name: view.document_count for name, view in self._indices.items()}
        self._engine.delete_where({"paper_id": {"$in": sorted(targets)}})
        self._rebuild_chunk_mappings()
        return {name: before[name] - self._indices[name].document_count for name in self._indices}

    def _rebuild_chunk_mappings(self) -> None:
        self._chunk_mappings = {name: {doc_id: position for position, doc_id in view.index_to_docstore_id.items()} for name, view in self._indices.items()}

    def save_index(
        self,
        index_name: Optional[str] = None,
        *,
        extra_files: Optional[Mapping[str, str | bytes]] = None,
    ):
        if self._engine is None:
            raise ValueError("No unified index exists to save")
        if index_name is not None and index_name not in self._indices:
            raise ValueError(f"Index view {index_name} is not loaded")
        path = self.index_config.index_dir / self.index_config.unified_index_name
        self._engine.save_local(path, extra_files=extra_files)
        logger.info("Unified RAGFlow index saved: %s", path)

    def load_index(self, index_name: Optional[str] = None) -> Optional[Dict[str, RAGFlowIndexView]]:
        path = self.index_config.index_dir / self.index_config.unified_index_name
        if not path.exists():
            logger.info("Unified RAGFlow index not found: %s", path)
            return None
        try:
            engine = RAGFlowSearchEngine.load_local(path, self.embedding_model, self.engine_spec)
        except Exception as exc:
            logger.warning("Unified RAGFlow index rejected: %s", exc)
            return None
        self._engine = engine
        available_types = sorted({value for document in engine._documents.values() for value in (document.metadata.get("index_types") or [])})
        self._indices = {name: engine.view(name) for name in available_types}
        self._rebuild_chunk_mappings()
        if index_name is not None:
            view = self._indices.get(index_name)
            return {index_name: view} if view else None
        return self._indices or None

    def similarity_search(self, index_name: str, query: str, k: int = 5, filter_dict: Optional[dict] = None) -> List[Document]:
        if index_name not in self._indices:
            raise ValueError(f"Index {index_name} is not loaded")
        return self._indices[index_name].similarity_search(query, k=k, filter=filter_dict)

    def similarity_search_with_score(self, index_name: str, query: str, k: int = 5, filter_dict: Optional[dict] = None) -> List[dict]:
        if index_name not in self._indices:
            raise ValueError(f"Index {index_name} is not loaded")
        ranked = self._indices[index_name].similarity_search_with_score(query, k=k, filter=filter_dict)
        return [{"content": doc.page_content, "metadata": doc.metadata, "score": score} for doc, score in ranked]
