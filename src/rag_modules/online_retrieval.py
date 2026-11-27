"""RAGFlow-shaped online retrieval orchestration from query to ranked evidence.

The persisted search engine remains responsible for vectors, lexical tokens and
strict metadata matching.  This module owns the request-scoped stages that were
previously spread across ``main.py`` and compatibility helpers:

query plan -> filters -> search pool -> rerank pool -> threshold -> parent
resolution -> deduplication -> final K -> observable response.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from langchain_core.documents import Document

from ..rag_contracts import Evidence, IndexType, RetrievalRequest, RetrievalResponse, TaskType
from .evidence_reranker import PairScorer, score_text_candidates
from .ragflow_search_engine import SearchCandidate


_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_YEAR_RE = re.compile(r"(20[0-2]\d)\s*年?")


class QueryTransformProvider(Protocol):
    """Optional provider used only when a query-transform feature is enabled."""

    def translate(self, query: str, target_language: str) -> str: ...

    def extract_keywords(self, query: str, limit: int) -> Sequence[str]: ...


class InvalidEvidenceMetadataError(ValueError):
    """Raised when a retrieved document cannot satisfy the public evidence contract."""


class DashScopeQueryTransformProvider:
    """Lazy Alibaba-Bailian query transformer with plain-text bounded outputs."""

    def __init__(self, model_name: str, api_key: str) -> None:
        self.model_name = str(model_name).strip()
        self.api_key = str(api_key).strip()
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            if not self.api_key:
                raise RuntimeError("DASHSCOPE_API_KEY is required for query transformation")
            from langchain_community.chat_models.tongyi import ChatTongyi

            self._llm = ChatTongyi(
                model=self.model_name,
                api_key=self.api_key,
                temperature=0,
                max_tokens=256,
            )
        return self._llm

    def _invoke(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        return str(getattr(response, "content", response)).strip()

    def translate(self, query: str, target_language: str) -> str:
        return self._invoke(
            "Translate the academic search query below into "
            f"{target_language}. Return only the translated query; preserve "
            f"numbers, named entities and technical terms.\nQuery: {query}"
        )

    def extract_keywords(self, query: str, limit: int) -> Sequence[str]:
        raw = self._invoke(
            f"Extract at most {int(limit)} precise academic search keywords from "
            f"the query. Return comma-separated keywords only.\nQuery: {query}"
        )
        return tuple(
            item.strip()
            for item in re.split(r"[,，;；\n]", raw)
            if item.strip()
        )[:limit]


@dataclass(frozen=True)
class OnlineRetrievalSettings:
    candidate_pool_size: int = 64
    rerank_candidate_count: int = 64
    similarity_threshold: float = 0.2
    dense_fallback_threshold: float = 0.17
    allow_dense_fallback: bool = True
    auto_metadata_filter: bool = True
    translation_enabled: bool = False
    translation_target: str = "English"
    keyword_expansion_enabled: bool = False
    keyword_limit: int = 3
    model_rerank_enabled: bool = True
    lexical_weight: float = 0.7
    model_weight: float = 0.3
    resolve_parents: bool = True
    deduplicate: bool = True

    def __post_init__(self) -> None:
        if self.candidate_pool_size < 1 or self.rerank_candidate_count < 1:
            raise ValueError("candidate and rerank pool sizes must be positive")
        if self.rerank_candidate_count > self.candidate_pool_size:
            raise ValueError("rerank_candidate_count cannot exceed candidate_pool_size")
        for name in ("similarity_threshold", "dense_fallback_threshold"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be between zero and one")
        if abs((self.lexical_weight + self.model_weight) - 1.0) > 1e-9:
            raise ValueError("lexical_weight and model_weight must sum to one")
        if self.keyword_limit < 1:
            raise ValueError("keyword_limit must be positive")


@dataclass(frozen=True)
class QueryPlan:
    original_query: str
    retrieval_query: str
    rerank_query: str
    filters: Mapping[str, Any]
    transformations: Tuple[Mapping[str, Any], ...]
    keywords: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_query": self.original_query,
            "retrieval_query": self.retrieval_query,
            "rerank_query": self.rerank_query,
            "filters": dict(self.filters),
            "transformations": [dict(item) for item in self.transformations],
            "keywords": list(self.keywords),
        }


@dataclass(frozen=True)
class RankedCandidate:
    document: Document
    dense_score: float
    lexical_score: float
    fused_score: float
    model_score: Optional[float]
    final_score: float
    retrieval_stage: str
    rank_before_rerank: int

    @property
    def evidence_id(self) -> str:
        return str(self.document.metadata.get("evidence_id") or self.document.metadata.get("chunk_id") or "")


class QueryProcessor:
    """Build one auditable query plan and fail back to the original query."""

    FUZZY_TIME_MAPPING = {
        "最新": (2022, 2026),
        "最近": (2022, 2026),
        "近年来": (2020, 2026),
        "recent": (2022, 2026),
        "latest": (2022, 2026),
    }

    def __init__(
        self,
        settings: OnlineRetrievalSettings,
        provider: Optional[QueryTransformProvider] = None,
    ) -> None:
        self.settings = settings
        self.provider = provider

    def process(self, query: str, explicit_filters: Mapping[str, Any]) -> QueryPlan:
        original = str(query).strip()
        if not original:
            raise ValueError("query must not be empty")
        transformations: List[Mapping[str, Any]] = []
        inferred = self._infer_metadata(original) if self.settings.auto_metadata_filter else {}
        filters = self._merge_filters(inferred, explicit_filters)
        transformations.append(
            {
                "stage": "metadata_filter",
                "status": "applied" if inferred else "no_inferred_filter",
                "inferred": inferred,
                "explicit": dict(explicit_filters),
            }
        )

        retrieval_query = original
        if self.settings.translation_enabled and _CJK_RE.search(original):
            if self.provider is None:
                transformations.append(
                    {"stage": "translation", "status": "fallback", "reason": "provider_unavailable"}
                )
            else:
                try:
                    translated = str(
                        self.provider.translate(original, self.settings.translation_target)
                    ).strip()
                    if translated:
                        retrieval_query = translated
                        transformations.append(
                            {
                                "stage": "translation",
                                "status": "applied",
                                "target": self.settings.translation_target,
                            }
                        )
                    else:
                        transformations.append(
                            {"stage": "translation", "status": "fallback", "reason": "empty_output"}
                        )
                except Exception as exc:
                    transformations.append(
                        {
                            "stage": "translation",
                            "status": "fallback",
                            "reason": type(exc).__name__,
                        }
                    )
        else:
            transformations.append(
                {"stage": "translation", "status": "disabled_or_not_required"}
            )

        keywords: Tuple[str, ...] = ()
        if self.settings.keyword_expansion_enabled:
            if self.provider is None:
                transformations.append(
                    {"stage": "keyword_expansion", "status": "fallback", "reason": "provider_unavailable"}
                )
            else:
                try:
                    keywords = self._unique_keywords(
                        self.provider.extract_keywords(
                            retrieval_query, self.settings.keyword_limit
                        )
                    )
                    if keywords:
                        retrieval_query = f"{retrieval_query} {' '.join(keywords)}".strip()
                    transformations.append(
                        {
                            "stage": "keyword_expansion",
                            "status": "applied" if keywords else "empty_output",
                            "count": len(keywords),
                        }
                    )
                except Exception as exc:
                    transformations.append(
                        {
                            "stage": "keyword_expansion",
                            "status": "fallback",
                            "reason": type(exc).__name__,
                        }
                    )
        else:
            transformations.append(
                {"stage": "keyword_expansion", "status": "disabled"}
            )

        return QueryPlan(
            original_query=original,
            retrieval_query=retrieval_query,
            rerank_query=retrieval_query,
            filters=filters,
            transformations=tuple(transformations),
            keywords=keywords,
        )

    @classmethod
    def _infer_metadata(cls, query: str) -> Dict[str, Any]:
        years = [int(value) for value in _YEAR_RE.findall(query)]
        filters: Dict[str, Any] = {}
        lowered = query.lower()
        if len(years) >= 2:
            filters["year"] = {"$gte": years[0], "$lte": years[1]}
        elif years:
            year = years[0]
            if any(token in query for token in ("以后", "之后", "以来")) or "after" in lowered:
                filters["year"] = {"$gte": year}
            elif any(token in query for token in ("以前", "之前")) or "before" in lowered:
                filters["year"] = {"$lte": year}
            else:
                filters["year"] = year
        else:
            for word, bounds in cls.FUZZY_TIME_MAPPING.items():
                if word in lowered:
                    filters["year"] = {"$gte": bounds[0], "$lte": bounds[1]}
                    break
        if any(word in lowered for word in ("高质量", "权威", "可靠", "original")):
            filters["keywords_source"] = "original"
        return filters

    @staticmethod
    def _merge_filters(
        inferred: Mapping[str, Any], explicit: Mapping[str, Any]
    ) -> Dict[str, Any]:
        result = dict(inferred)
        result.update(dict(explicit))
        return result

    def _unique_keywords(self, values: Sequence[str]) -> Tuple[str, ...]:
        result: List[str] = []
        seen = set()
        for value in values:
            normalized = str(value).strip()
            key = normalized.casefold()
            if not normalized or key in seen:
                continue
            seen.add(key)
            result.append(normalized)
            if len(result) >= self.settings.keyword_limit:
                break
        return tuple(result)


class OnlineRetrievalPipeline:
    """Execute the complete local online retrieval path with traceable stages."""

    def __init__(
        self,
        settings: OnlineRetrievalSettings,
        *,
        query_processor: Optional[QueryProcessor] = None,
        reranker: Optional[PairScorer] = None,
    ) -> None:
        self.settings = settings
        self.query_processor = query_processor or QueryProcessor(settings)
        self.reranker = reranker

    def execute(
        self,
        request: RetrievalRequest,
        *,
        route: IndexType,
        index: Any,
        corpus_version: str,
        normalized_filters: Mapping[str, Any],
        evidence_factory: Callable[[Document, float, Optional[str]], Evidence],
    ) -> RetrievalResponse:
        plan = self.query_processor.process(request.query, normalized_filters)
        trace: Dict[str, Any] = {
            "pipeline": "ragflow_online_v1",
            "query_plan": plan.to_dict(),
            "route": route.value,
            "candidate_pool_size": self.settings.candidate_pool_size,
            "rerank_candidate_count": self.settings.rerank_candidate_count,
            "final_k": request.top_k,
            "similarity_threshold": self.settings.similarity_threshold,
        }

        if not hasattr(index, "search_candidates"):
            return self._legacy_execute(
                request,
                route=route,
                index=index,
                corpus_version=corpus_version,
                plan=plan,
                trace=trace,
                evidence_factory=evidence_factory,
            )

        try:
            search_pool = list(
                index.search_candidates(
                    plan.retrieval_query,
                    k=self.settings.candidate_pool_size,
                    filter=plan.filters or None,
                )
            )
            trace["initial_candidate_count"] = len(search_pool)
            trace["search_stage"] = "hybrid"

            if not search_pool and self.settings.allow_dense_fallback:
                search_pool = list(
                    index.search_candidates(
                        plan.retrieval_query,
                        k=self.settings.candidate_pool_size,
                        filter=plan.filters or None,
                        dense_only=True,
                    )
                )
                trace["search_stage"] = "dense_fallback"
                trace["dense_fallback_count"] = len(search_pool)

            if not search_pool:
                trace.update(rerank_status="not_run", threshold_pass_count=0, final_count=0)
                return RetrievalResponse.no_evidence(
                    query=request.query,
                    route=route,
                    corpus_version=corpus_version,
                    trace=trace,
                )

            ranked = self._rerank(plan, search_pool, trace)
            threshold = (
                self.settings.dense_fallback_threshold
                if trace["search_stage"] == "dense_fallback"
                else self.settings.similarity_threshold
            )
            thresholded = [item for item in ranked if item.final_score >= threshold]
            trace["applied_threshold"] = threshold
            trace["threshold_pass_count"] = len(thresholded)

            resolved = self._resolve_parents(index, thresholded, trace)
            deduplicated = self._deduplicate(resolved, trace)
            final = deduplicated[: request.top_k]
            trace["final_count"] = len(final)
            trace["candidates"] = [self._candidate_trace(item, rank + 1) for rank, item in enumerate(final)]

            if not final:
                return RetrievalResponse.no_evidence(
                    query=request.query,
                    route=route,
                    corpus_version=corpus_version,
                    trace=trace,
                )

            score_kind = (
                "ragflow_token_model_similarity_higher_is_better"
                if trace.get("rerank_status") == "model"
                else "ragflow_hybrid_similarity_higher_is_better"
            )
            evidence = tuple(
                evidence_factory(item.document, item.final_score, score_kind)
                for item in final
            )
            return RetrievalResponse.ok(
                query=request.query,
                route=route,
                corpus_version=corpus_version,
                results=evidence,
                trace=trace,
            )
        except InvalidEvidenceMetadataError as exc:
            trace["failure_stage"] = "evidence_materialization"
            trace["failure_type"] = type(exc).__name__
            return RetrievalResponse.error(
                query=request.query,
                route=route,
                corpus_version=corpus_version,
                error_code="INVALID_EVIDENCE_METADATA",
                message=str(exc),
                trace=trace,
            )
        except Exception as exc:
            trace["failure_stage"] = trace.get("search_stage", "query_or_search")
            trace["failure_type"] = type(exc).__name__
            return RetrievalResponse.error(
                query=request.query,
                route=route,
                corpus_version=corpus_version,
                error_code="RETRIEVAL_FAILED",
                message=f"{type(exc).__name__}: {exc}",
                trace=trace,
            )

    def _legacy_execute(
        self,
        request: RetrievalRequest,
        *,
        route: IndexType,
        index: Any,
        corpus_version: str,
        plan: QueryPlan,
        trace: Dict[str, Any],
        evidence_factory: Callable[[Document, float, Optional[str]], Evidence],
    ) -> RetrievalResponse:
        """Compatibility boundary for tests/old stores without observable pools."""

        trace["pipeline"] = "legacy_store_compatibility"
        try:
            ranked = index.similarity_search_with_score(
                plan.retrieval_query,
                k=request.top_k,
                filter=plan.filters or None,
            )
        except Exception as exc:
            return RetrievalResponse.error(
                query=request.query,
                route=route,
                corpus_version=corpus_version,
                error_code="RETRIEVAL_FAILED",
                message=f"{type(exc).__name__}: {exc}",
                trace=trace,
            )
        trace.update(initial_candidate_count=len(ranked), rerank_status="not_supported", final_count=len(ranked))
        if not ranked:
            return RetrievalResponse.no_evidence(
                query=request.query,
                route=route,
                corpus_version=corpus_version,
                trace=trace,
            )
        try:
            evidence = tuple(evidence_factory(document, float(score), None) for document, score in ranked)
        except InvalidEvidenceMetadataError as exc:
            trace["failure_stage"] = "evidence_materialization"
            trace["failure_type"] = type(exc).__name__
            return RetrievalResponse.error(
                query=request.query,
                route=route,
                corpus_version=corpus_version,
                error_code="INVALID_EVIDENCE_METADATA",
                message=str(exc),
                trace=trace,
            )
        return RetrievalResponse.ok(
            query=request.query,
            route=route,
            corpus_version=corpus_version,
            results=evidence,
            trace=trace,
        )

    def _rerank(
        self,
        plan: QueryPlan,
        search_pool: Sequence[SearchCandidate],
        trace: Dict[str, Any],
    ) -> List[RankedCandidate]:
        pool = list(search_pool[: self.settings.rerank_candidate_count])
        trace["rerank_input_count"] = len(pool)
        trace["model_rerank_requested"] = self.settings.model_rerank_enabled
        trace["model_reranker_available"] = self.reranker is not None
        model_scores: Tuple[float, ...] = ()
        final_scores = tuple(candidate.fused_score for candidate in pool)
        if self.settings.model_rerank_enabled and self.reranker is not None and pool:
            try:
                scores = score_text_candidates(
                    plan.rerank_query,
                    [candidate.document.page_content for candidate in pool],
                    [candidate.lexical_score for candidate in pool],
                    self.reranker,
                    lexical_weight=self.settings.lexical_weight,
                    model_weight=self.settings.model_weight,
                )
                model_scores = scores.model_scores
                final_scores = scores.final_scores
                trace["rerank_status"] = "model"
            except Exception as exc:
                trace["rerank_status"] = "fallback_standard"
                trace["rerank_failure_type"] = type(exc).__name__
        else:
            trace["rerank_status"] = "standard"

        ranked = [
            RankedCandidate(
                document=candidate.document,
                dense_score=candidate.dense_score,
                lexical_score=candidate.lexical_score,
                fused_score=candidate.fused_score,
                model_score=(model_scores[index] if model_scores else None),
                final_score=float(final_scores[index]),
                retrieval_stage=candidate.retrieval_stage,
                rank_before_rerank=index + 1,
            )
            for index, candidate in enumerate(pool)
        ]
        return sorted(
            ranked,
            key=lambda item: (-item.final_score, item.rank_before_rerank, item.evidence_id),
        )

    def _resolve_parents(
        self,
        index: Any,
        candidates: Sequence[RankedCandidate],
        trace: Dict[str, Any],
    ) -> List[RankedCandidate]:
        if not self.settings.resolve_parents or not hasattr(index, "get_document"):
            trace.update(parent_resolved_count=0, parent_unresolved_count=0)
            return list(candidates)
        resolved: List[RankedCandidate] = []
        resolved_count = 0
        unresolved_count = 0
        for candidate in candidates:
            parent_id = candidate.document.metadata.get("parent_id")
            if not parent_id:
                resolved.append(candidate)
                continue
            parent = index.get_document(str(parent_id))
            if parent is None:
                unresolved_count += 1
                resolved.append(candidate)
                continue
            metadata = dict(parent.metadata)
            children = list(metadata.get("child_chunks") or [])
            if candidate.evidence_id and candidate.evidence_id not in children:
                children.append(candidate.evidence_id)
            metadata["child_chunks"] = children
            metadata["retrieved_via_child"] = candidate.evidence_id
            resolved.append(replace(candidate, document=Document(page_content=parent.page_content, metadata=metadata)))
            resolved_count += 1
        trace.update(parent_resolved_count=resolved_count, parent_unresolved_count=unresolved_count)
        return resolved

    def _deduplicate(
        self,
        candidates: Sequence[RankedCandidate],
        trace: Dict[str, Any],
    ) -> List[RankedCandidate]:
        if not self.settings.deduplicate:
            trace["deduplicated_count"] = 0
            return list(candidates)
        seen = set()
        kept: List[RankedCandidate] = []
        for candidate in candidates:
            metadata = candidate.document.metadata
            paper_id = str(metadata.get("paper_id") or "")
            evidence_id = candidate.evidence_id
            body_hash = hashlib.sha256(
                " ".join(candidate.document.page_content.split()).casefold().encode("utf-8")
            ).hexdigest()
            key = (paper_id, evidence_id or body_hash)
            content_key = (paper_id, body_hash)
            if key in seen or content_key in seen:
                continue
            seen.add(key)
            seen.add(content_key)
            kept.append(candidate)
        trace["deduplicated_count"] = len(candidates) - len(kept)
        return kept

    @staticmethod
    def _candidate_trace(candidate: RankedCandidate, final_rank: int) -> Dict[str, Any]:
        metadata = candidate.document.metadata
        return {
            "final_rank": final_rank,
            "rank_before_rerank": candidate.rank_before_rerank,
            "evidence_id": candidate.evidence_id,
            "paper_id": metadata.get("paper_id"),
            "dense_score": candidate.dense_score,
            "lexical_score": candidate.lexical_score,
            "fused_score": candidate.fused_score,
            "model_score": candidate.model_score,
            "final_score": candidate.final_score,
            "retrieval_stage": candidate.retrieval_stage,
        }
