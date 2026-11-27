"""Stable boundary objects shared by BI_Reasearch and its consumers.

The contract deliberately contains no FAISS, LangChain, or LLM types.  Retrieval
internals may change without forcing BI_Agent to understand those details.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


class ContractValidationError(ValueError):
    """Raised when a request or response would violate the public contract."""


class RetrievalStatus(str, Enum):
    OK = "ok"
    NO_EVIDENCE = "no_evidence"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class IndexType(str, Enum):
    ABSTRACT_KEYWORDS = "abstract_keywords"
    PARAGRAPH = "paragraph"
    SECTION = "section"


class TaskType(str, Enum):
    PAPER_DISCOVERY = "paper_discovery"
    EVIDENCE_LOOKUP = "evidence_lookup"
    SECTION_CONTEXT = "section_context"


def _require_text(name: str, value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ContractValidationError(f"{name} must not be empty")
    return normalized


@dataclass(frozen=True)
class RetrievalRequest:
    """Transport-neutral retrieval request."""

    query: str
    task_type: TaskType
    top_k: int = 5
    filters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "query", _require_text("query", self.query))
        if self.top_k <= 0:
            raise ContractValidationError("top_k must be greater than zero")
        object.__setattr__(self, "filters", dict(self.filters))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "task_type": self.task_type.value,
            "top_k": self.top_k,
            "filters": dict(self.filters),
        }


@dataclass(frozen=True)
class Citation:
    """Deterministic locator for one evidence unit.

    ``pdf_page_*`` refers to positions in the source PDF, not publication page
    numbers such as ``101-112`` from a journal citation.
    """

    evidence_id: str
    paper_id: str
    title: str
    authors: Tuple[str, ...]
    chunk_id: str
    pdf_page_start: int
    pdf_page_end: int
    year: Optional[int] = None
    doi: Optional[str] = None
    section_title: Optional[str] = None
    pdf_path: Optional[str] = None
    pdf_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("evidence_id", "paper_id", "title", "chunk_id"):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))

        normalized_authors = tuple(
            author.strip() for author in self.authors if author and author.strip()
        )
        object.__setattr__(self, "authors", normalized_authors)

        if self.pdf_page_start < 1 or self.pdf_page_end < 1:
            raise ContractValidationError("PDF page numbers must be positive")
        if self.pdf_page_end < self.pdf_page_start:
            raise ContractValidationError(
                "pdf_page_end must be greater than or equal to pdf_page_start"
            )

        if self.doi is not None:
            object.__setattr__(self, "doi", self.doi.strip() or None)
        if self.section_title is not None:
            object.__setattr__(
                self, "section_title", self.section_title.strip() or None
            )
        if self.pdf_path is not None:
            object.__setattr__(self, "pdf_path", self.pdf_path.strip() or None)
        if self.pdf_sha256 is not None:
            digest = self.pdf_sha256.strip().lower() or None
            if digest is not None and not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ContractValidationError("pdf_sha256 must be a lowercase SHA-256")
            object.__setattr__(self, "pdf_sha256", digest)
        if bool(self.pdf_path) != bool(self.pdf_sha256):
            raise ContractValidationError(
                "pdf_path and pdf_sha256 must be present together"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "doi": self.doi,
            "pdf_page_start": self.pdf_page_start,
            "pdf_page_end": self.pdf_page_end,
            "section_title": self.section_title,
            "chunk_id": self.chunk_id,
            "pdf_path": self.pdf_path,
            "pdf_sha256": self.pdf_sha256,
        }

    def format(self, reference_number: Optional[int] = None) -> str:
        """Return a stable human-readable citation without invoking an LLM."""

        prefix = f"[{reference_number}] " if reference_number is not None else ""
        author_text = ", ".join(self.authors) if self.authors else "作者未知"
        year_text = str(self.year) if self.year is not None else "年份未知"
        page_text = (
            str(self.pdf_page_start)
            if self.pdf_page_start == self.pdf_page_end
            else f"{self.pdf_page_start}-{self.pdf_page_end}"
        )
        parts = [
            f"{prefix}{author_text}. {self.title}. {year_text}.",
            f"PDF页 {page_text}.",
        ]
        if self.section_title:
            parts.append(f"章节: {self.section_title}.")
        if self.doi:
            parts.append(f"DOI: {self.doi}.")
        parts.append(f"证据ID: {self.evidence_id}.")
        return " ".join(parts)


@dataclass(frozen=True)
class EvidenceProvenance:
    """Extraction provenance kept separate from citation identity.

    These fields describe how metadata and a passage were produced.  They are
    intentionally optional so older indices remain readable while callers can
    still distinguish extracted values from inferred or fallback values.
    """

    title_source: str = "unknown"
    authors_source: str = "unknown"
    doi_source: str = "unknown"
    section_id: Optional[str] = None
    section_source: Optional[str] = None
    parent_id: Optional[str] = None
    section_part_index: Optional[int] = None
    child_evidence_ids: Tuple[str, ...] = ()
    is_complete_section: bool = False

    def __post_init__(self) -> None:
        for name in ("title_source", "authors_source", "doi_source"):
            object.__setattr__(
                self, name, _require_text(name, str(getattr(self, name)))
            )
        object.__setattr__(
            self,
            "child_evidence_ids",
            tuple(str(value).strip() for value in self.child_evidence_ids if str(value).strip()),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title_source": self.title_source,
            "authors_source": self.authors_source,
            "doi_source": self.doi_source,
            "section_id": self.section_id,
            "section_source": self.section_source,
            "parent_id": self.parent_id,
            "section_part_index": self.section_part_index,
            "child_evidence_ids": list(self.child_evidence_ids),
            "is_complete_section": self.is_complete_section,
        }


@dataclass(frozen=True)
class Evidence:
    """One ranked piece of source-grounded evidence."""

    content: str
    index_type: IndexType
    citation: Citation
    score: Optional[float] = None
    score_kind: str = "unknown"
    provenance: EvidenceProvenance = field(default_factory=EvidenceProvenance)

    def __post_init__(self) -> None:
        object.__setattr__(self, "content", _require_text("content", self.content))
        object.__setattr__(
            self, "score_kind", _require_text("score_kind", self.score_kind)
        )

    def to_dict(self) -> Dict[str, Any]:
        result = self.citation.to_dict()
        result.update(
            {
                "content": self.content,
                "score": self.score,
                "score_kind": self.score_kind,
                "index_type": self.index_type.value,
                "provenance": self.provenance.to_dict(),
            }
        )
        return result


@dataclass(frozen=True)
class RetrievalResponse:
    """Public response contract with explicit empty and failure states."""

    status: RetrievalStatus
    query: str
    results: Tuple[Evidence, ...] = ()
    route: Optional[IndexType] = None
    corpus_version: Optional[str] = None
    error_code: Optional[str] = None
    message: Optional[str] = None
    trace: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "query", _require_text("query", self.query))
        object.__setattr__(self, "results", tuple(self.results))
        object.__setattr__(self, "trace", dict(self.trace))

        if self.status is RetrievalStatus.OK:
            if not self.results:
                raise ContractValidationError("ok response must contain evidence")
            if self.route is None or not self.corpus_version:
                raise ContractValidationError(
                    "ok response requires route and corpus_version"
                )
        elif self.results:
            raise ContractValidationError(
                f"{self.status.value} response must not contain evidence"
            )

        if self.status in (RetrievalStatus.ERROR, RetrievalStatus.UNAVAILABLE):
            if not self.error_code or not self.message:
                raise ContractValidationError(
                    f"{self.status.value} response requires error_code and message"
                )

    @classmethod
    def ok(
        cls,
        *,
        query: str,
        route: IndexType,
        corpus_version: str,
        results: Sequence[Evidence],
        trace: Optional[Mapping[str, Any]] = None,
    ) -> "RetrievalResponse":
        return cls(
            status=RetrievalStatus.OK,
            query=query,
            route=route,
            corpus_version=_require_text("corpus_version", corpus_version),
            results=tuple(results),
            trace=dict(trace or {}),
        )

    @classmethod
    def no_evidence(
        cls,
        *,
        query: str,
        route: IndexType,
        corpus_version: str,
        trace: Optional[Mapping[str, Any]] = None,
    ) -> "RetrievalResponse":
        return cls(
            status=RetrievalStatus.NO_EVIDENCE,
            query=query,
            route=route,
            corpus_version=_require_text("corpus_version", corpus_version),
            trace=dict(trace or {}),
        )

    @classmethod
    def unavailable(
        cls,
        *,
        query: str,
        error_code: str,
        message: str,
        route: Optional[IndexType] = None,
        corpus_version: Optional[str] = None,
        trace: Optional[Mapping[str, Any]] = None,
    ) -> "RetrievalResponse":
        return cls(
            status=RetrievalStatus.UNAVAILABLE,
            query=query,
            route=route,
            corpus_version=corpus_version,
            error_code=_require_text("error_code", error_code),
            message=_require_text("message", message),
            trace=dict(trace or {}),
        )

    @classmethod
    def error(
        cls,
        *,
        query: str,
        error_code: str,
        message: str,
        route: Optional[IndexType] = None,
        corpus_version: Optional[str] = None,
        trace: Optional[Mapping[str, Any]] = None,
    ) -> "RetrievalResponse":
        """Build a deterministic execution-error response with no evidence."""

        return cls(
            status=RetrievalStatus.ERROR,
            query=query,
            route=route,
            corpus_version=corpus_version,
            error_code=_require_text("error_code", error_code),
            message=_require_text("message", message),
            trace=dict(trace or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "query": self.query,
            "route": self.route.value if self.route else None,
            "corpus_version": self.corpus_version,
            "results": [result.to_dict() for result in self.results],
            "trace": dict(self.trace),
            "error": (
                {"code": self.error_code, "message": self.message}
                if self.error_code
                else None
            ),
        }
