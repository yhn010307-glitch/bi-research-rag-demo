"""Local RAGFlow-aligned document engine.

The implementation mirrors the execution semantics used by the pinned RAGFlow
source while remaining self-contained for this repository:

* one document engine owns vectors, full-text tokens and metadata;
* metadata is applied before dense and lexical ranking;
* vectors are stored under an explicit ``q_<dimension>_vec`` schema;
* dense and lexical candidates are fused with a fixed weight;
* persisted indices are rejected unless their complete embedding/search
  fingerprint matches the configured engine.

It deliberately does not claim byte-for-byte parity with any of RAGFlow's
optional Elasticsearch/Infinity/OceanBase backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from array import array
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import unicodedata
import uuid

import faiss
import jieba
import numpy as np
from langchain_core.documents import Document


_MIXED_ATOM_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*|[\u3400-\u9fff]+")
_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_HTML_TAG_RE = re.compile(r"</?(?:table|td|caption|tr|th)(?: [^<>]{0,12})?>", re.IGNORECASE)
_STOP_WORDS = {
    "请问", "您", "你", "我", "他", "是", "的", "就", "有", "于", "及", "即", "在", "为", "最",
    "从", "以", "了", "将", "与", "吗", "吧", "中", "什么", "怎么", "哪个", "哪些", "啥", "相关",
}


def _normalized_atoms(text: str) -> List[str]:
    normalized = unicodedata.normalize("NFKC", _HTML_TAG_RE.sub(" ", text or "")).lower()
    return [match.group(0) for match in _MIXED_ATOM_RE.finditer(normalized)]


def tokenize_full_text(text: str) -> List[str]:
    """RAGFlow-shaped coarse tokens using a local dictionary segmenter."""

    tokens: List[str] = []
    for atom in _normalized_atoms(text):
        if _CJK_RE.search(atom):
            tokens.extend(token.strip() for token in jieba.cut(atom, cut_all=False) if token.strip())
        else:
            tokens.append(atom)
    return tokens


def fine_grained_tokenize(text: str) -> List[str]:
    """RAGFlow-shaped fine tokens used by the full-text index."""

    tokens: List[str] = []
    for atom in _normalized_atoms(text):
        if _CJK_RE.search(atom):
            tokens.extend(token.strip() for token in jieba.cut_for_search(atom) if token.strip())
        else:
            tokens.append(atom)
    return tokens


def _unique_in_order(tokens: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(token for token in tokens if token and token not in _STOP_WORDS))


def _base_term_weight(token: str) -> float:
    if re.fullmatch(r"[0-9,.]{2,}", token):
        return 2.0
    if re.fullmatch(r"[a-z]{1,2}", token):
        return 0.01
    return 1.0


def _tokens_to_weight_dict(tokens: Sequence[str]) -> Tuple[Dict[str, float], List[str]]:
    """Mirror RAGFlow's unigram(0.4)+adjacent-bigram(0.6) token dictionary."""

    if not tokens:
        return {}, []
    raw = [_base_term_weight(token) for token in tokens]
    total = float(sum(raw)) or 1.0
    weights = [value / total for value in raw]
    result: Dict[str, float] = {}
    order: List[str] = []

    def add(term: str, value: float) -> None:
        if term not in result:
            order.append(term)
            result[term] = 0.0
        result[term] += value

    for index, (token, weight) in enumerate(zip(tokens, weights)):
        add(token, weight * 0.4)
        if index + 1 < len(tokens):
            add(token + tokens[index + 1], max(weight, weights[index + 1]) * 0.6)
    return result, order


def token_similarity(query_tokens: Sequence[str], document_tokens: Sequence[str]) -> float:
    query_dict, order = _tokens_to_weight_dict(query_tokens)
    document_dict, _ = _tokens_to_weight_dict(document_tokens)
    if not query_dict or not document_dict:
        return 0.0
    matched = 1e-9 + sum(query_dict[token] for token in order if token in document_dict)
    total = 1e-9 + sum(query_dict[token] for token in order)
    return float(matched / total)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


def _matches_value(actual: Any, condition: Any) -> bool:
    if isinstance(condition, Mapping):
        for operator, expected in condition.items():
            if operator == "$eq" and actual != expected:
                return False
            if operator == "$neq" and actual == expected:
                return False
            if operator in {"$gt", "$gte", "$lt", "$lte"}:
                try:
                    if operator == "$gt" and not actual > expected:
                        return False
                    if operator == "$gte" and not actual >= expected:
                        return False
                    if operator == "$lt" and not actual < expected:
                        return False
                    if operator == "$lte" and not actual <= expected:
                        return False
                except TypeError:
                    return False
            if operator == "$in":
                expected_values = list(expected)
                if isinstance(actual, (list, tuple, set)):
                    if not any(value in expected_values for value in actual):
                        return False
                elif actual not in expected_values:
                    return False
            if operator == "$nin":
                expected_values = list(expected)
                if isinstance(actual, (list, tuple, set)):
                    if any(value in expected_values for value in actual):
                        return False
                elif actual in expected_values:
                    return False
            if operator == "$contains":
                if not isinstance(actual, (list, tuple, set, str)) or expected not in actual:
                    return False
            if operator not in {"$eq", "$neq", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$contains"}:
                raise ValueError(f"Unsupported metadata operator: {operator}")
        return True
    if isinstance(actual, (list, tuple, set)):
        return condition in actual
    return actual == condition


def metadata_matches(metadata: Mapping[str, Any], filters: Optional[Mapping[str, Any]]) -> bool:
    """Evaluate the strict filter subset used by the public retrieval contract."""

    if not filters:
        return True
    for key, condition in filters.items():
        if key == "$and":
            if not all(metadata_matches(metadata, item) for item in condition):
                return False
            continue
        if key == "$or":
            if not any(metadata_matches(metadata, item) for item in condition):
                return False
            continue
        if key not in metadata or not _matches_value(metadata.get(key), condition):
            return False
    return True


@dataclass(frozen=True)
class RAGFlowEngineSpec:
    embedding_id: str
    embedding_revision: str
    embedding_fingerprint: str
    dimension: int
    title_weight: float = 0.1
    vector_weight: float = 0.3
    search_methods: Tuple[str, ...] = ("full_text", "embedding")
    candidate_top_k: int = 1024
    num_candidates: int = 2048
    query_encoding: str = "encode_query"
    document_encoding: str = "encode_document"
    lexical_tokenizer: str = "jieba-ragflow-shape-v1"
    lexical_rerank: str = "ragflow-token-similarity-v1"

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("embedding dimension must be positive")
        if not 0.0 <= self.title_weight <= 1.0:
            raise ValueError("title_weight must be between zero and one")
        if not 0.0 <= self.vector_weight <= 1.0:
            raise ValueError("vector_weight must be between zero and one")
        if not self.search_methods:
            raise ValueError("at least one search method is required")

    @property
    def vector_field(self) -> str:
        return f"q_{self.dimension}_vec"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "embedding_id": self.embedding_id,
            "embedding_revision": self.embedding_revision,
            "embedding_fingerprint": self.embedding_fingerprint,
            "dimension": self.dimension,
            "title_weight": self.title_weight,
            "vector_weight": self.vector_weight,
            "search_methods": list(self.search_methods),
            "candidate_top_k": self.candidate_top_k,
            "num_candidates": self.num_candidates,
            "query_encoding": self.query_encoding,
            "document_encoding": self.document_encoding,
            "lexical_tokenizer": self.lexical_tokenizer,
            "lexical_rerank": self.lexical_rerank,
            "vector_field": self.vector_field,
        }

    @property
    def signature(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SearchCandidate:
    """One observable hybrid-search candidate before final retrieval policy."""

    document: Document
    dense_score: float
    lexical_score: float
    fused_score: float
    retrieval_stage: str = "hybrid"

    @property
    def evidence_id(self) -> str:
        return str(self.document.metadata.get("evidence_id") or self.document.metadata.get("chunk_id") or "")


class _DistanceStrategy:
    name = "MAX_INNER_PRODUCT"


class _DocStore:
    def __init__(self, documents: Mapping[str, Document]):
        self._documents = documents

    def search(self, key: str) -> Optional[Document]:
        return self._documents.get(str(key))


class _IndexStats:
    def __init__(self, owner: "RAGFlowSearchEngine | RAGFlowIndexView"):
        self._owner = owner

    @property
    def d(self) -> int:
        return self._owner.dimension

    @property
    def ntotal(self) -> int:
        return self._owner.document_count


class RAGFlowSearchEngine:
    """Unified dense/full-text/metadata engine with deterministic persistence."""

    schema_version = 2
    distance_strategy = _DistanceStrategy()
    score_kind = "ragflow_hybrid_similarity_higher_is_better"

    def __init__(self, embeddings: Any, spec: RAGFlowEngineSpec):
        self.embeddings = embeddings
        self.spec = spec
        self.dimension = spec.dimension
        self._documents: Dict[str, Document] = {}
        self._vectors: Dict[str, np.ndarray] = {}
        self._ordered_ids: List[str] = []
        self._matrix = np.empty((0, self.dimension), dtype=np.float32)
        self._faiss = faiss.IndexFlatIP(self.dimension)
        self._lexical_postings: Dict[str, array] = {}
        self._lexical_nonempty: set[int] = set()
        self.index = _IndexStats(self)
        self.docstore = _DocStore(self._documents)
        self.index_to_docstore_id: Dict[int, str] = {}

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def manifest(self) -> Dict[str, Any]:
        metadata_keys = sorted({key for doc in self._documents.values() for key in doc.metadata})
        documents_hash = hashlib.sha256(
            "\n".join(
                f"{doc_id}:{hashlib.sha256(self._documents[doc_id].page_content.encode('utf-8')).hexdigest()}:{_canonical_json(self._documents[doc_id].metadata)}"
                for doc_id in self._ordered_ids
            ).encode("utf-8")
        ).hexdigest()
        return {
            "schema_version": self.schema_version,
            "engine": "local_ragflow_aligned_hybrid",
            "engine_signature": self.spec.signature,
            "embedding": self.spec.to_dict(),
            "document_count": self.document_count,
            "documents_sha256": documents_hash,
            "metadata_keys": metadata_keys,
            "filter_timing": "before_dense_and_full_text_ranking",
            "vector_metric": "normalized_inner_product_cosine",
            "lexical_backend": {"name": "jieba", "version": getattr(jieba, "__version__", "unknown")},
            "final_score": "0.7*ragflow_token_similarity+0.3*cosine",
        }

    def _document_id(self, document: Document, fallback: int = 0) -> str:
        metadata = document.metadata
        value = metadata.get("chunk_id") or metadata.get("evidence_id")
        if value:
            return str(value)
        digest = hashlib.sha256(
            f"{fallback}\0{document.page_content}\0{_canonical_json(metadata)}".encode("utf-8")
        ).hexdigest()
        return f"chunk_{digest[:24]}"

    def _prepare_document(self, document: Document, doc_id: str) -> Document:
        metadata = dict(document.metadata)
        title = str(metadata.get("title") or metadata.get("docnm_kwd") or "")
        important = metadata.get("keywords") or metadata.get("important_kwd") or []
        if isinstance(important, str):
            important = [important]
        content_tokens = tokenize_full_text(document.page_content)
        title_tokens = tokenize_full_text(title)
        metadata.update(
            {
                "chunk_id": doc_id,
                "doc_id": str(metadata.get("paper_id") or metadata.get("doc_id") or ""),
                "content_with_weight": document.page_content,
                "content_ltks": " ".join(content_tokens),
                "content_sm_ltks": " ".join(fine_grained_tokenize(document.page_content)),
                "title_tks": " ".join(title_tokens),
                "docnm_kwd": title,
                "kb_id": str(metadata.get("category") or metadata.get("kb_id") or ""),
                "available_int": int(metadata.get("available_int", 1)),
                "page_num_int": int(metadata.get("pdf_page_start") or metadata.get("page_num_int") or 0),
                "chunk_order_int": int(metadata.get("chunk_index") or metadata.get("chunk_order_int") or 0),
                "position_int": metadata.get("pdf_positions") or metadata.get("position_int") or [],
                "doc_type_kwd": str(metadata.get("doc_type") or metadata.get("doc_type_kwd") or "text"),
                "important_kwd": list(important),
                "question_tks": str(metadata.get("question_tks") or ""),
                "embedding_model": self.spec.embedding_id,
                "embedding_revision": self.spec.embedding_revision,
                "embedding_fingerprint": self.spec.embedding_fingerprint,
                "embedding_dimension": self.spec.dimension,
                "embedding_vector_field": self.spec.vector_field,
                "embedding_input_recipe": f"{1.0 - self.spec.title_weight:.1f}*content+{self.spec.title_weight:.1f}*title",
                "retrieval_methods": list(self.spec.search_methods),
            }
        )
        return Document(page_content=document.page_content, metadata=_json_safe(metadata))

    def _embed_documents(self, documents: Sequence[Document]) -> np.ndarray:
        contents = [doc.page_content for doc in documents]
        titles = [str(doc.metadata.get("title") or doc.metadata.get("docnm_kwd") or "") for doc in documents]
        if hasattr(self.embeddings, "embed_documents_with_titles"):
            vectors = self.embeddings.embed_documents_with_titles(
                contents, titles, title_weight=self.spec.title_weight
            )
        else:
            content_vectors = _normalize_rows(np.asarray(self.embeddings.embed_documents(contents)))
            if self.spec.title_weight and any(titles):
                title_vectors = _normalize_rows(np.asarray(self.embeddings.embed_documents(titles)))
                vectors = (
                    (1.0 - self.spec.title_weight) * content_vectors
                    + self.spec.title_weight * title_vectors
                )
            else:
                vectors = content_vectors
        vectors = _normalize_rows(np.asarray(vectors, dtype=np.float32))
        if vectors.shape != (len(documents), self.dimension):
            raise ValueError(
                f"Embedding shape mismatch: expected {(len(documents), self.dimension)}, got {vectors.shape}"
            )
        return vectors

    def add_documents(self, documents: Sequence[Document], ids: Optional[Sequence[str]] = None) -> List[str]:
        if not documents:
            return []
        resolved_ids = [
            str(ids[index]) if ids is not None else self._document_id(document, index)
            for index, document in enumerate(documents)
        ]
        if len(set(resolved_ids)) != len(resolved_ids):
            raise ValueError("chunk IDs must be unique within one upsert batch")
        prepared = [self._prepare_document(document, doc_id) for document, doc_id in zip(documents, resolved_ids)]
        vectors = self._embed_documents(prepared)
        return self.add_documents_with_vectors(prepared, vectors, ids=resolved_ids, already_prepared=True)

    def add_documents_with_vectors(
        self,
        documents: Sequence[Document],
        vectors: Sequence[Sequence[float]] | np.ndarray,
        *,
        ids: Optional[Sequence[str]] = None,
        already_prepared: bool = False,
    ) -> List[str]:
        """Upsert documents with verified vectors, used for cache-safe migration."""

        if not documents:
            return []
        resolved_ids = [
            str(ids[index]) if ids is not None else self._document_id(document, index)
            for index, document in enumerate(documents)
        ]
        if len(set(resolved_ids)) != len(resolved_ids):
            raise ValueError("chunk IDs must be unique within one upsert batch")
        prepared = (
            list(documents)
            if already_prepared
            else [self._prepare_document(document, doc_id) for document, doc_id in zip(documents, resolved_ids)]
        )
        normalized_vectors = _normalize_rows(np.asarray(vectors, dtype=np.float32))
        if normalized_vectors.shape != (len(prepared), self.dimension):
            raise ValueError(
                f"Embedding shape mismatch: expected {(len(prepared), self.dimension)}, got {normalized_vectors.shape}"
            )
        for doc_id, document, vector in zip(resolved_ids, prepared, normalized_vectors):
            existing = self._documents.get(doc_id)
            if existing:
                old_types = set(existing.metadata.get("index_types") or [])
                new_types = set(document.metadata.get("index_types") or [])
                document.metadata["index_types"] = sorted(old_types | new_types)
            self._documents[doc_id] = document
            self._vectors[doc_id] = np.asarray(vector, dtype=np.float32)
        self._refresh()
        return resolved_ids

    def delete(self, ids: Sequence[str]) -> bool:
        changed = False
        for doc_id in ids:
            key = str(doc_id)
            changed = self._documents.pop(key, None) is not None or changed
            self._vectors.pop(key, None)
        if changed:
            self._refresh()
        return changed

    def delete_where(self, filters: Mapping[str, Any]) -> int:
        ids = [doc_id for doc_id, doc in self._documents.items() if metadata_matches(doc.metadata, filters)]
        self.delete(ids)
        return len(ids)

    def _refresh(self) -> None:
        self._ordered_ids = sorted(self._documents)
        if self._ordered_ids:
            self._matrix = np.ascontiguousarray(
                np.vstack([self._vectors[doc_id] for doc_id in self._ordered_ids]), dtype=np.float32
            )
        else:
            self._matrix = np.empty((0, self.dimension), dtype=np.float32)
        self._faiss = faiss.IndexFlatIP(self.dimension)
        if len(self._matrix):
            self._faiss.add(self._matrix)
        self.index_to_docstore_id = {index: doc_id for index, doc_id in enumerate(self._ordered_ids)}
        # Like RAGFlow's engine-level full-text index, prepare document terms
        # once on load/upsert/delete, not once per query. The existing token
        # similarity uses only document dictionary MEMBERSHIP; document weights
        # never contribute to its numerator. Index its exact unigram/bigram
        # keys, preserving field repetition and cross-field adjacent pairs.
        postings: Dict[str, array] = {}
        nonempty: set[int] = set()
        if "full_text" in self.spec.search_methods:
            for position in range(len(self._ordered_ids)):
                tokens = self._document_rerank_tokens(position)
                if not tokens:
                    continue
                nonempty.add(position)
                terms = set(tokens)
                terms.update(left + right for left, right in zip(tokens, tokens[1:]))
                for term in terms:
                    postings.setdefault(term, array("I")).append(position)
        self._lexical_postings = postings
        self._lexical_nonempty = nonempty

    def _eligible_positions(self, filters: Optional[Mapping[str, Any]]) -> List[int]:
        return [
            index
            for index, doc_id in enumerate(self._ordered_ids)
            if metadata_matches(self._documents[doc_id].metadata, filters)
        ]

    def _dense_scores(self, query: str, eligible: Sequence[int]) -> Dict[int, float]:
        if "embedding" not in self.spec.search_methods or not eligible:
            return {}
        vector = _normalize_rows(np.asarray(self.embeddings.embed_query(query), dtype=np.float32))[0]
        if vector.shape[0] != self.dimension:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.dimension}, got {vector.shape[0]}"
            )
        positions = np.asarray(eligible, dtype=np.int64)
        limit = min(len(positions), self.spec.candidate_top_k)
        # RAGFlow pushes metadata filters into engine search. Keep exact FlatIP
        # here (no ANN recall/parameter change), but actually use the index.
        params = faiss.SearchParameters()
        selector = faiss.IDSelectorBatch(positions)
        params.sel = selector
        budget = min(len(positions), max(limit, self.spec.num_candidates))
        distances, labels = self._faiss.search(vector.reshape(1, -1), budget, params=params)
        selected = labels[0][labels[0] >= 0]
        # FlatIP ties can be returned in reverse ID order. If an overfetch cap
        # cuts a tie (including tiny BLAS rounding differences), retrieve the
        # boundary range before restoring the previous stable position order.
        if budget < len(positions) and distances[0, limit - 1] - distances[0, -1] <= 1e-6:
            radius = float(distances[0, limit - 1]) - 1e-6
            _, _, selected = self._faiss.range_search(vector.reshape(1, -1), radius, params=params)
        selected = np.sort(selected)
        scores = self._matrix[selected] @ vector
        order = np.argsort(-scores, kind="stable")[:limit]
        return {int(selected[item]): float(scores[item]) for item in order}

    def _query_tokens(self, query: str) -> List[str]:
        return _unique_in_order(tokenize_full_text(query) + fine_grained_tokenize(query))[:256]

    def _document_rerank_tokens(self, position: int) -> List[str]:
        metadata = self._documents[self._ordered_ids[position]].metadata
        content = _unique_in_order(str(metadata.get("content_ltks") or "").split())
        title = str(metadata.get("title_tks") or "").split()
        important = metadata.get("important_kwd") or []
        if isinstance(important, str):
            important = [important]
        important_tokens = tokenize_full_text(" ".join(str(value) for value in important))
        question = str(metadata.get("question_tks") or "").split()
        # RAGFlow RerankStandard: content + title*2 + important*5 + question*6.
        return content + title * 2 + important_tokens * 5 + question * 6

    def _lexical_scores(self, query: str, eligible: Sequence[int]) -> Dict[int, float]:
        if "full_text" not in self.spec.search_methods or not eligible:
            return {}
        query_terms = self._query_tokens(query)
        if not query_terms:
            return {}
        query_weights, term_order = _tokens_to_weight_dict(query_terms)
        if not query_weights:
            return {}
        allowed = set(eligible)
        contributions: Dict[int, List[float]] = {}
        # Each query dictionary is built exactly once. Postings visit only
        # documents containing a query term, in query order so float summation
        # remains identical to token_similarity, not an approximate scorer.
        for term in term_order:
            for position in self._lexical_postings.get(term, ()):
                if position in allowed:
                    contributions.setdefault(position, []).append(query_weights[term])
        denominator = 1e-9 + sum(query_weights[term] for term in term_order)
        scores = {
            position: float((1e-9 + sum(values)) / denominator)
            for position, values in contributions.items()
        }
        # The old scorer assigns epsilon (not zero) to nonmatching nonempty
        # documents. Retain that behavior and stable ties, even for no-hit
        # queries, instead of silently changing fallback/fusion policy.
        fillers = 0
        for position in eligible:
            if position in self._lexical_nonempty and position not in scores:
                scores[position] = float(1e-9 / denominator)
                fillers += 1
                if fillers >= self.spec.candidate_top_k:
                    break
        ordered = sorted(scores, key=lambda item: (-scores[item], item))[: self.spec.candidate_top_k]
        return {position: scores[position] for position in ordered}

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Mapping[str, Any]] = None,
        **_: Any,
    ) -> List[Tuple[Document, float]]:
        return [
            (candidate.document, candidate.fused_score)
            for candidate in self.search_candidates(query, k=k, filter=filter)
        ]

    def search_candidates(
        self,
        query: str,
        *,
        k: int,
        filter: Optional[Mapping[str, Any]] = None,
        dense_only: bool = False,
    ) -> List[SearchCandidate]:
        """Return scored candidates without applying final-K or answer policy.

        RAGFlow keeps the search pool separate from the rerank pool and final
        page size.  This method is that search-pool boundary for the local
        exact engine; ``similarity_search_with_score`` remains a compatibility
        adapter for older callers.
        """

        if k <= 0:
            raise ValueError("k must be positive")
        eligible = self._eligible_positions(filter)
        if not eligible:
            return []
        dense = self._dense_scores(query, eligible)
        lexical = {} if dense_only else self._lexical_scores(query, eligible)
        candidates = set(dense) | set(lexical)
        if not candidates:
            return []
        scores: Dict[int, float] = {}
        for position in candidates:
            dense_unit = dense.get(position, 0.0)
            lexical_unit = lexical.get(position, 0.0)
            if dense and lexical:
                score = self.spec.vector_weight * dense_unit + (1.0 - self.spec.vector_weight) * lexical_unit
            elif dense:
                score = dense_unit
            else:
                score = lexical_unit
            scores[position] = float(score)
        ranked = sorted(scores, key=lambda item: (-scores[item], self._ordered_ids[item]))[:k]
        stage = "dense_fallback" if dense_only else "hybrid"
        return [
            SearchCandidate(
                document=self._documents[self._ordered_ids[position]],
                dense_score=float(dense.get(position, 0.0)),
                lexical_score=float(lexical.get(position, 0.0)),
                fused_score=float(scores[position]),
                retrieval_stage=stage,
            )
            for position in ranked
        ]

    def documents_matching(
        self,
        filters: Optional[Mapping[str, Any]] = None,
    ) -> List[Document]:
        """Return stored documents matching strict metadata filters."""

        return [
            self._documents[doc_id]
            for doc_id in self._ordered_ids
            if metadata_matches(self._documents[doc_id].metadata, filters)
        ]

    def get_document(self, document_id: str) -> Optional[Document]:
        """Resolve a stored parent/chunk ID without inventing a synthetic parent."""

        return self._documents.get(str(document_id))

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        return [doc for doc, _score in self.similarity_search_with_score(query, k=k, filter=filter, **kwargs)]

    def save_local(
        self,
        path: str | Path,
        *,
        extra_files: Optional[Mapping[str, str | bytes]] = None,
    ) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = destination.with_name(f".{destination.name}.tmp-{uuid.uuid4().hex}")
        backup_dir = destination.with_name(f".{destination.name}.last-good")
        temp_dir.mkdir(parents=False, exist_ok=False)
        try:
            (temp_dir / "manifest.json").write_text(
                json.dumps(self.manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with (temp_dir / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
                for doc_id in self._ordered_ids:
                    document = self._documents[doc_id]
                    handle.write(
                        json.dumps(
                            {"id": doc_id, "page_content": document.page_content, "metadata": _json_safe(document.metadata)},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )
            np.save(temp_dir / "vectors.npy", self._matrix, allow_pickle=False)
            for relative, payload in sorted((extra_files or {}).items()):
                relative_path = Path(relative)
                if (
                    relative_path.is_absolute()
                    or ".." in relative_path.parts
                    or len(relative_path.parts) != 1
                ):
                    raise ValueError(f"Unsafe index sidecar path: {relative}")
                target = temp_dir / relative_path
                if isinstance(payload, bytes):
                    target.write_bytes(payload)
                else:
                    target.write_text(str(payload), encoding="utf-8")

            # Validate the complete candidate before touching the last-good
            # directory.  The actual switch below is a same-volume rename.
            self.__class__.load_local(temp_dir, self.embeddings, self.spec)
            # Persist the canonical float32 matrix. The flat IP index is rebuilt
            # exactly on load; this also avoids FAISS's Windows path writer
            # limitation under non-ASCII workspace parents.
            if backup_dir.exists():
                # Recover an interrupted prior switch before creating a new
                # backup. Never discard the only known-good directory.
                self.__class__.load_local(destination, self.embeddings, self.spec)
                if backup_dir.exists():
                    raise OSError("Cannot safely recover the last-good index directory")
            if destination.exists():
                destination.replace(backup_dir)
            try:
                try:
                    temp_dir.replace(destination)
                except PermissionError:
                    # Windows sandbox/AV filters can reject a directory rename
                    # even on one volume. Keep last-good until a validated copy
                    # exists, then finish the same compensation protocol.
                    shutil.copytree(temp_dir, destination)
                    self.__class__.load_local(destination, self.embeddings, self.spec)
                    shutil.rmtree(temp_dir)
            except Exception:
                if destination.exists():
                    shutil.rmtree(destination, ignore_errors=True)
                if backup_dir.exists():
                    backup_dir.replace(destination)
                raise
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

    @classmethod
    def load_local(
        cls,
        path: str | Path,
        embeddings: Any,
        expected_spec: RAGFlowEngineSpec,
    ) -> "RAGFlowSearchEngine":
        source = Path(path)
        backup = source.with_name(f".{source.name}.last-good")
        if not source.exists() and backup.exists():
            backup.replace(source)
        try:
            return cls._load_local_directory(source, embeddings, expected_spec)
        except Exception:
            if not backup.exists():
                raise
            # A process may have stopped after creating a partial destination
            # but before removing last-good. Serve the verified old directory;
            # the next successful save will replace the partial candidate.
            engine = cls._load_local_directory(backup, embeddings, expected_spec)
            try:
                if source.exists():
                    shutil.rmtree(source)
                backup.replace(source)
            except OSError:
                # Serving the verified backup is safer than failing startup.
                # A future save refuses to discard it if repair is still blocked.
                pass
            return engine

    @classmethod
    def _load_local_directory(
        cls,
        source: Path,
        embeddings: Any,
        expected_spec: RAGFlowEngineSpec,
    ) -> "RAGFlowSearchEngine":
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != cls.schema_version:
            raise ValueError("RAGFlow index schema version mismatch")
        if manifest.get("engine_signature") != expected_spec.signature:
            raise ValueError(
                "RAGFlow index embedding/search fingerprint mismatch; rebuild required"
            )
        engine = cls(embeddings, expected_spec)
        documents: Dict[str, Document] = {}
        with (source / "documents.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line)
                documents[str(payload["id"])] = Document(
                    page_content=payload["page_content"], metadata=payload["metadata"]
                )
        vectors = np.load(source / "vectors.npy", allow_pickle=False)
        ordered_ids = sorted(documents)
        if vectors.shape != (len(ordered_ids), expected_spec.dimension):
            raise ValueError("Persisted vector matrix shape does not match manifest")
        engine._documents.update(documents)
        engine._vectors.update(
            {doc_id: np.asarray(vector, dtype=np.float32) for doc_id, vector in zip(ordered_ids, vectors)}
        )
        engine._refresh()
        if engine.manifest["documents_sha256"] != manifest.get("documents_sha256"):
            raise ValueError("Persisted document metadata/content hash mismatch")
        return engine

    def view(self, index_type: str) -> "RAGFlowIndexView":
        return RAGFlowIndexView(self, index_type)


class RAGFlowIndexView:
    """Compatibility view over one unified RAGFlowSearchEngine collection."""

    distance_strategy = _DistanceStrategy()
    score_kind = RAGFlowSearchEngine.score_kind

    def __init__(self, engine: RAGFlowSearchEngine, index_type: str):
        self.engine = engine
        self.index_type = index_type
        self.dimension = engine.dimension
        self.index = _IndexStats(self)
        self.docstore = engine.docstore

    @property
    def document_count(self) -> int:
        return sum(
            1
            for document in self.engine._documents.values()
            if self.index_type in (document.metadata.get("index_types") or [])
        )

    @property
    def index_to_docstore_id(self) -> Dict[int, str]:
        ids = [
            doc_id
            for doc_id in self.engine._ordered_ids
            if self.index_type in (self.engine._documents[doc_id].metadata.get("index_types") or [])
        ]
        return {position: doc_id for position, doc_id in enumerate(ids)}

    def _merge_filter(self, filters: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
        base = {"index_types": {"$contains": self.index_type}}
        return {"$and": [base, dict(filters)]} if filters else base

    def similarity_search_with_score(self, query: str, k: int = 5, filter=None, **kwargs):
        return self.engine.similarity_search_with_score(
            query, k=k, filter=self._merge_filter(filter), **kwargs
        )

    def search_candidates(self, query: str, *, k: int, filter=None, dense_only: bool = False):
        return self.engine.search_candidates(
            query,
            k=k,
            filter=self._merge_filter(filter),
            dense_only=dense_only,
        )

    def documents_matching(self, filters=None):
        return self.engine.documents_matching(self._merge_filter(filters))

    def get_document(self, document_id: str) -> Optional[Document]:
        document = self.engine.get_document(document_id)
        if document is None:
            return None
        if self.index_type not in (document.metadata.get("index_types") or []):
            return None
        return document

    def similarity_search(self, query: str, k: int = 5, filter=None, **kwargs):
        return [doc for doc, _score in self.similarity_search_with_score(query, k=k, filter=filter, **kwargs)]

    def add_documents(self, documents: Sequence[Document], ids: Optional[Sequence[str]] = None):
        prepared = []
        for document in documents:
            metadata = dict(document.metadata)
            metadata["index_types"] = sorted(set(metadata.get("index_types") or []) | {self.index_type})
            prepared.append(Document(page_content=document.page_content, metadata=metadata))
        return self.engine.add_documents(prepared, ids=ids)

    def delete(self, ids: Sequence[str]) -> bool:
        return self.engine.delete(ids)

