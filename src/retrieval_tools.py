"""Narrow, transport-neutral retrieval tools for BI_Reasearch consumers.

The public surface contains three business actions rather than one universal
search method.  Internally they may reuse the same FAISS retrieval engine, but
their request and result types stay distinct so an Agent cannot accidentally
ask a paper-discovery tool to behave like a section reader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Dict, Mapping, Optional, Tuple, TypeVar, Union
from uuid import uuid4

from .rag_contracts import (
    ContractValidationError,
    Evidence,
    RetrievalRequest,
    RetrievalResponse,
    RetrievalStatus,
    TaskType,
)


CONTRACT_VERSION = "3.0"
PAPER_SEARCH_TOOL = "search_papers"
EVIDENCE_SEARCH_TOOL = "search_evidence_passages"
SECTION_SEARCH_TOOL = "search_section_passages"


class SearchStatus(str, Enum):
    """Mechanical tool outcome; it does not judge answer sufficiency."""

    OK = "ok"
    NO_HITS = "no_hits"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class KeywordsSource(str, Enum):
    ORIGINAL = "original"
    LLM_INFERRED = "llm_inferred"
    PATTERN_MATCHED = "pattern_matched"
    UNAVAILABLE = "unavailable"


def _required_text(name: str, value: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ContractValidationError(f"{name} must not be empty")
    return normalized


def _optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return str(value).strip() or None


def _validate_year_range(year_from: Optional[int], year_to: Optional[int]) -> None:
    for name, value in (("year_from", year_from), ("year_to", year_to)):
        if value is not None and not 1900 <= value <= 2100:
            raise ContractValidationError(f"{name} must be between 1900 and 2100")
    if year_from is not None and year_to is not None and year_from > year_to:
        raise ContractValidationError("year_from must not exceed year_to")


def _validate_paper_id(value: Optional[str]) -> Optional[str]:
    normalized = _optional_text(value)
    if normalized and not re.fullmatch(r"paper_[0-9a-f]{16}", normalized):
        raise ContractValidationError(
            "paper_id must match the canonical form paper_<16 lowercase hex chars>"
        )
    return normalized


@dataclass(frozen=True)
class PaperSearchFilters:
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    category: Optional[str] = None
    keywords_source: Optional[KeywordsSource] = None

    def __post_init__(self) -> None:
        _validate_year_range(self.year_from, self.year_to)
        object.__setattr__(self, "category", _optional_text(self.category))
        if self.keywords_source is not None and not isinstance(
            self.keywords_source, KeywordsSource
        ):
            raise ContractValidationError("keywords_source must be a KeywordsSource")

    def to_engine_filters(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        if self.year_from is not None:
            result["year_from"] = self.year_from
        if self.year_to is not None:
            result["year_to"] = self.year_to
        if self.category:
            result["category"] = self.category
        if self.keywords_source:
            result["keywords_source"] = self.keywords_source.value
        return result


@dataclass(frozen=True)
class EvidenceSearchFilters:
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    category: Optional[str] = None
    paper_id: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_year_range(self.year_from, self.year_to)
        object.__setattr__(self, "category", _optional_text(self.category))
        object.__setattr__(self, "paper_id", _validate_paper_id(self.paper_id))

    def to_engine_filters(self) -> Dict[str, Any]:
        return _passage_filter_dict(self)


@dataclass(frozen=True)
class SectionSearchFilters:
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    category: Optional[str] = None
    paper_id: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_year_range(self.year_from, self.year_to)
        object.__setattr__(self, "category", _optional_text(self.category))
        object.__setattr__(self, "paper_id", _validate_paper_id(self.paper_id))

    def to_engine_filters(self) -> Dict[str, Any]:
        return _passage_filter_dict(self)


def _passage_filter_dict(filters: Union[EvidenceSearchFilters, SectionSearchFilters]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if filters.year_from is not None:
        result["year_from"] = filters.year_from
    if filters.year_to is not None:
        result["year_to"] = filters.year_to
    if filters.category:
        result["category"] = filters.category
    if filters.paper_id:
        result["paper_id"] = filters.paper_id
    return result


def _validate_request(instance: Any) -> None:
    object.__setattr__(instance, "query", _required_text("query", instance.query))
    object.__setattr__(
        instance, "request_id", _required_text("request_id", instance.request_id)
    )
    if not 1 <= instance.limit <= 20:
        raise ContractValidationError("limit must be between 1 and 20")


@dataclass(frozen=True)
class PaperSearchRequest:
    query: str
    limit: int = 5
    filters: PaperSearchFilters = field(default_factory=PaperSearchFilters)
    request_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        _validate_request(self)
        if not isinstance(self.filters, PaperSearchFilters):
            raise ContractValidationError("filters must be PaperSearchFilters")

    def to_dict(self) -> Dict[str, Any]:
        return _request_dict(PAPER_SEARCH_TOOL, self)


@dataclass(frozen=True)
class EvidenceSearchRequest:
    query: str
    limit: int = 5
    filters: EvidenceSearchFilters = field(default_factory=EvidenceSearchFilters)
    request_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        _validate_request(self)
        if not isinstance(self.filters, EvidenceSearchFilters):
            raise ContractValidationError("filters must be EvidenceSearchFilters")

    def to_dict(self) -> Dict[str, Any]:
        return _request_dict(EVIDENCE_SEARCH_TOOL, self)


@dataclass(frozen=True)
class SectionSearchRequest:
    query: str
    limit: int = 5
    filters: SectionSearchFilters = field(default_factory=SectionSearchFilters)
    request_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self) -> None:
        _validate_request(self)
        if not isinstance(self.filters, SectionSearchFilters):
            raise ContractValidationError("filters must be SectionSearchFilters")

    def to_dict(self) -> Dict[str, Any]:
        return _request_dict(SECTION_SEARCH_TOOL, self)


def _request_dict(tool_name: str, request: Any) -> Dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "tool_name": tool_name,
        "request_id": request.request_id,
        "query": request.query,
        "limit": request.limit,
        "filters": request.filters.to_engine_filters(),
    }


@dataclass(frozen=True)
class SearchToolError:
    code: str
    message: str
    retryable: bool
    next_action: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "next_action": self.next_action,
        }


@dataclass(frozen=True)
class PaperHit:
    paper_id: str
    evidence_id: str
    title: str
    title_source: str
    authors: Tuple[str, ...]
    year: Optional[int]
    doi: Optional[str]
    abstract_excerpt: str
    raw_score: Optional[float]
    score_semantics: str
    pdf_page_start: int = 1
    pdf_page_end: int = 1
    pdf_path: Optional[str] = None
    pdf_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return _dataclass_dict(self)


@dataclass(frozen=True)
class EvidencePassageHit:
    evidence_id: str
    paper_id: str
    title: str
    title_source: str
    authors: Tuple[str, ...]
    year: Optional[int]
    doi: Optional[str]
    section_id: Optional[str]
    section_title: Optional[str]
    pdf_page_start: int
    pdf_page_end: int
    content: str
    raw_score: Optional[float]
    score_semantics: str
    pdf_path: Optional[str] = None
    pdf_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return _dataclass_dict(self)


@dataclass(frozen=True)
class SectionPassageHit:
    evidence_id: str
    paper_id: str
    title: str
    title_source: str
    section_id: Optional[str]
    section_title: Optional[str]
    section_source: Optional[str]
    pdf_page_start: int
    pdf_page_end: int
    content: str
    section_part_index: Optional[int]
    child_evidence_ids: Tuple[str, ...]
    is_fallback: bool
    is_complete_section: bool
    raw_score: Optional[float]
    score_semantics: str
    pdf_path: Optional[str] = None
    pdf_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return _dataclass_dict(self)


def _dataclass_dict(value: Any) -> Dict[str, Any]:
    result = dict(value.__dict__)
    # PDF byte identity is carried across the in-process generation boundary,
    # but remains deliberately absent from the public retrieval JSON schema.
    result.pop("pdf_path", None)
    result.pop("pdf_sha256", None)
    if isinstance(value, PaperHit):
        result.pop("pdf_page_start", None)
        result.pop("pdf_page_end", None)
    for key, item in tuple(result.items()):
        if isinstance(item, tuple):
            result[key] = list(item)
    return result


HitT = TypeVar("HitT", PaperHit, EvidencePassageHit, SectionPassageHit)


@dataclass(frozen=True)
class _ResponseBase:
    request_id: str
    status: SearchStatus
    corpus_version: Optional[str]
    results: Tuple[Any, ...] = ()
    error: Optional[SearchToolError] = None
    trace: Mapping[str, Any] = field(default_factory=dict)
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _required_text("request_id", self.request_id))
        object.__setattr__(self, "results", tuple(self.results))
        object.__setattr__(self, "trace", dict(self.trace))
        if self.contract_version != CONTRACT_VERSION:
            raise ContractValidationError(
                f"contract_version must be {CONTRACT_VERSION}"
            )
        if self.status is SearchStatus.OK and not self.results:
            raise ContractValidationError("ok response must contain results")
        if self.status is not SearchStatus.OK and self.results:
            raise ContractValidationError("non-ok response must not contain results")
        if self.status in (SearchStatus.ERROR, SearchStatus.UNAVAILABLE) and not self.error:
            raise ContractValidationError("failure response requires structured error")
        if self.status in (SearchStatus.OK, SearchStatus.NO_HITS):
            if self.error is not None:
                raise ContractValidationError("successful search outcome must not contain error")
            if not self.corpus_version:
                raise ContractValidationError(
                    "ok/no_hits response requires corpus_version"
                )

    @property
    def tool_name(self) -> str:
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "tool_name": self.tool_name,
            "request_id": self.request_id,
            "status": self.status.value,
            "corpus_version": self.corpus_version,
            "results": [item.to_dict() for item in self.results],
            "error": self.error.to_dict() if self.error else None,
            "trace": dict(self.trace),
        }


@dataclass(frozen=True)
class PaperSearchResponse(_ResponseBase):
    results: Tuple[PaperHit, ...] = ()

    @property
    def tool_name(self) -> str:
        return PAPER_SEARCH_TOOL

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(not isinstance(item, PaperHit) for item in self.results):
            raise ContractValidationError("search_papers results must be PaperHit")


@dataclass(frozen=True)
class EvidenceSearchResponse(_ResponseBase):
    results: Tuple[EvidencePassageHit, ...] = ()

    @property
    def tool_name(self) -> str:
        return EVIDENCE_SEARCH_TOOL

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(not isinstance(item, EvidencePassageHit) for item in self.results):
            raise ContractValidationError(
                "search_evidence_passages results must be EvidencePassageHit"
            )


@dataclass(frozen=True)
class SectionSearchResponse(_ResponseBase):
    results: Tuple[SectionPassageHit, ...] = ()

    @property
    def tool_name(self) -> str:
        return SECTION_SEARCH_TOOL

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(not isinstance(item, SectionPassageHit) for item in self.results):
            raise ContractValidationError(
                "search_section_passages results must be SectionPassageHit"
            )


@dataclass(frozen=True)
class IntentDecision:
    task_type: TaskType
    confidence: float
    reason: str


class RetrievalIntentClassifier:
    """Classify retrieval action only; generation style remains independent."""

    SECTION_PATTERNS = (
        "章节", "整节", "完整上下文", "全文脉络", "section context",
        "methods 与 results", "methods and results",
    )
    PAPER_PATTERNS = (
        "推荐", "相关论文", "相关研究", "哪些论文", "研究热点", "趋势",
        "前沿", "recommend", "related papers", "latest papers",
    )

    def classify(self, query: str) -> IntentDecision:
        normalized = _required_text("query", query).lower()
        if any(pattern in normalized for pattern in self.SECTION_PATTERNS):
            return IntentDecision(TaskType.SECTION_CONTEXT, 1.0, "section_pattern")
        if any(pattern in normalized for pattern in self.PAPER_PATTERNS):
            return IntentDecision(TaskType.PAPER_DISCOVERY, 1.0, "paper_pattern")
        return IntentDecision(TaskType.EVIDENCE_LOOKUP, 0.5, "safe_default")


RequestT = Union[PaperSearchRequest, EvidenceSearchRequest, SectionSearchRequest]


class SpecializedRetrievalTools:
    """Three narrow public tools backed by the existing strict retrieval path."""

    def __init__(self, retrieval_module: Any):
        self._retrieval_module = retrieval_module

    def search_papers(self, request: PaperSearchRequest) -> PaperSearchResponse:
        response = self._run(request, TaskType.PAPER_DISCOVERY)
        return self._paper_response(request, response)

    def search_evidence_passages(
        self, request: EvidenceSearchRequest
    ) -> EvidenceSearchResponse:
        response = self._run(request, TaskType.EVIDENCE_LOOKUP)
        return self._evidence_response(request, response)

    def search_section_passages(
        self, request: SectionSearchRequest
    ) -> SectionSearchResponse:
        response = self._run(request, TaskType.SECTION_CONTEXT)
        return self._section_response(request, response)

    def _run(self, request: RequestT, task_type: TaskType) -> RetrievalResponse:
        return self._retrieval_module.retrieve_contract(
            RetrievalRequest(
                query=request.query,
                task_type=task_type,
                top_k=request.limit,
                filters=request.filters.to_engine_filters(),
            )
        )

    def _paper_response(
        self, request: PaperSearchRequest, response: RetrievalResponse
    ) -> PaperSearchResponse:
        common = self._response_common(request.request_id, response)
        results = tuple(self._paper_hit(item) for item in response.results)
        return PaperSearchResponse(results=results, **common)

    def _evidence_response(
        self, request: EvidenceSearchRequest, response: RetrievalResponse
    ) -> EvidenceSearchResponse:
        common = self._response_common(request.request_id, response)
        results = tuple(self._evidence_hit(item) for item in response.results)
        return EvidenceSearchResponse(results=results, **common)

    def _section_response(
        self, request: SectionSearchRequest, response: RetrievalResponse
    ) -> SectionSearchResponse:
        common = self._response_common(request.request_id, response)
        results = tuple(self._section_hit(item) for item in response.results)
        return SectionSearchResponse(results=results, **common)

    def _response_common(
        self, request_id: str, response: RetrievalResponse
    ) -> Dict[str, Any]:
        status_map = {
            RetrievalStatus.OK: SearchStatus.OK,
            RetrievalStatus.NO_EVIDENCE: SearchStatus.NO_HITS,
            RetrievalStatus.UNAVAILABLE: SearchStatus.UNAVAILABLE,
            RetrievalStatus.ERROR: SearchStatus.ERROR,
        }
        public_status = status_map[response.status]
        error = None
        if public_status in (SearchStatus.ERROR, SearchStatus.UNAVAILABLE):
            code = response.error_code or "UNKNOWN_RETRIEVAL_ERROR"
            retryable = code == "RETRIEVAL_FAILED"
            if public_status is SearchStatus.UNAVAILABLE:
                message = "Required retrieval index is unavailable."
                next_action = "Stop and report that the requested retrieval capability is unavailable."
            elif code in {"INVALID_FILTER", "UNSUPPORTED_FILTER"}:
                message = "The retrieval filters are invalid for this tool."
                next_action = "Correct the typed filters before retrying."
            elif code == "INVALID_EVIDENCE_METADATA":
                message = "Retrieved evidence failed schema validation."
                next_action = "Stop and report a corpus metadata integrity error."
            else:
                message = "Retrieval execution failed."
                next_action = "Retry once; if it fails again, report the tool failure."
            error = SearchToolError(code, message, retryable, next_action)
        return {
            "request_id": request_id,
            "status": public_status,
            "corpus_version": response.corpus_version,
            "error": error,
            "trace": dict(response.trace),
        }

    @staticmethod
    def _paper_hit(evidence: Evidence) -> PaperHit:
        citation = evidence.citation
        return PaperHit(
            paper_id=citation.paper_id,
            evidence_id=citation.evidence_id,
            title=citation.title,
            title_source=evidence.provenance.title_source,
            authors=citation.authors,
            year=citation.year,
            doi=citation.doi,
            abstract_excerpt=evidence.content,
            raw_score=evidence.score,
            score_semantics=evidence.score_kind,
            pdf_page_start=citation.pdf_page_start,
            pdf_page_end=citation.pdf_page_end,
            pdf_path=citation.pdf_path,
            pdf_sha256=citation.pdf_sha256,
        )

    @staticmethod
    def _evidence_hit(evidence: Evidence) -> EvidencePassageHit:
        citation = evidence.citation
        return EvidencePassageHit(
            evidence_id=citation.evidence_id,
            paper_id=citation.paper_id,
            title=citation.title,
            title_source=evidence.provenance.title_source,
            authors=citation.authors,
            year=citation.year,
            doi=citation.doi,
            section_id=evidence.provenance.section_id,
            section_title=citation.section_title,
            pdf_page_start=citation.pdf_page_start,
            pdf_page_end=citation.pdf_page_end,
            content=evidence.content,
            raw_score=evidence.score,
            score_semantics=evidence.score_kind,
            pdf_path=citation.pdf_path,
            pdf_sha256=citation.pdf_sha256,
        )

    @staticmethod
    def _section_hit(evidence: Evidence) -> SectionPassageHit:
        citation = evidence.citation
        section_source = evidence.provenance.section_source
        return SectionPassageHit(
            evidence_id=citation.evidence_id,
            paper_id=citation.paper_id,
            title=citation.title,
            title_source=evidence.provenance.title_source,
            section_id=evidence.provenance.section_id,
            section_title=citation.section_title,
            section_source=section_source,
            pdf_page_start=citation.pdf_page_start,
            pdf_page_end=citation.pdf_page_end,
            content=evidence.content,
            section_part_index=evidence.provenance.section_part_index,
            child_evidence_ids=evidence.provenance.child_evidence_ids,
            is_fallback=bool(
                section_source and str(section_source).startswith("fallback_")
            ),
            is_complete_section=evidence.provenance.is_complete_section,
            raw_score=evidence.score,
            score_semantics=evidence.score_kind,
            pdf_path=citation.pdf_path,
            pdf_sha256=citation.pdf_sha256,
        )
