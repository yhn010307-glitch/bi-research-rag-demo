"""Versioned PDF corpus manifest and idempotent incremental update workflow."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from langchain_core.documents import Document

from .data_preparation import CoreInfoExtractor, DocumentChunker, PDFLoader
from .canonical_metadata import CanonicalMetadataResolver
from .pdf_preprocessing import PIPELINE_VERSION


MANIFEST_SCHEMA_VERSION = 1


class ManifestValidationError(ValueError):
    """Raised when a persisted manifest cannot be trusted."""


@dataclass(frozen=True)
class ScannedPDF:
    relative_path: str
    absolute_path: Path = field(compare=False, repr=False)
    sha256: str
    size_bytes: int
    mtime_ns: int
    category: str

    @property
    def paper_id(self) -> str:
        # A document identity belongs to one corpus entry, not to its bytes.
        # Two copies with identical content must remain independently deletable.
        normalized_path = self.relative_path.replace("\\", "/").casefold()
        digest = hashlib.sha256(normalized_path.encode("utf-8")).hexdigest()
        return f"paper_{digest[:16]}"


@dataclass(frozen=True)
class ManifestEntry:
    relative_path: str
    sha256: str
    size_bytes: int
    mtime_ns: int
    category: str
    paper_id: str
    metadata_sources: Mapping[str, str] = field(default_factory=dict)
    chunk_counts: Mapping[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "mtime_ns": self.mtime_ns,
            "category": self.category,
            "paper_id": self.paper_id,
            "metadata_sources": dict(sorted(self.metadata_sources.items())),
            "chunk_counts": dict(sorted(self.chunk_counts.items())),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ManifestEntry":
        required = {
            "relative_path", "sha256", "size_bytes", "mtime_ns", "category", "paper_id"
        }
        missing = required - set(value)
        if missing:
            raise ManifestValidationError(f"manifest entry missing fields: {sorted(missing)}")
        return cls(
            relative_path=str(value["relative_path"]),
            sha256=str(value["sha256"]),
            size_bytes=int(value["size_bytes"]),
            mtime_ns=int(value["mtime_ns"]),
            category=str(value["category"]),
            paper_id=str(value["paper_id"]),
            metadata_sources=dict(value.get("metadata_sources") or {}),
            chunk_counts={
                str(key): int(count)
                for key, count in dict(value.get("chunk_counts") or {}).items()
            },
        )


@dataclass(frozen=True)
class CorpusSnapshot:
    corpus_version: str
    entries: Mapping[str, ManifestEntry]
    preprocessing_version: Optional[str] = None
    exists: bool = True


@dataclass(frozen=True)
class CorpusChanges:
    added: Tuple[str, ...] = ()
    modified: Tuple[str, ...] = ()
    deleted: Tuple[str, ...] = ()
    unchanged: Tuple[str, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)


@dataclass(frozen=True)
class IncrementalUpdateResult:
    changes: CorpusChanges
    corpus_version: str
    removed_paper_ids: Tuple[str, ...]
    added_chunk_counts: Mapping[str, int]
    manifest_written: bool


class CorpusManifest:
    """Scan PDFs, compare content hashes, and persist a deterministic version."""

    def __init__(
        self,
        corpus_root: Path,
        manifest_path: Path,
        preprocessing_version: str = PIPELINE_VERSION,
        categories: Optional[Tuple[str, ...]] = None,
    ):
        self.corpus_root = Path(corpus_root).resolve()
        self.manifest_path = Path(manifest_path)
        if not preprocessing_version.strip():
            raise ValueError("preprocessing_version must not be empty")
        self.preprocessing_version = preprocessing_version
        self.categories = tuple(categories or ())

    def scan(self) -> Dict[str, ScannedPDF]:
        if not self.corpus_root.exists():
            raise FileNotFoundError(f"corpus root does not exist: {self.corpus_root}")

        scanned: Dict[str, ScannedPDF] = {}
        candidates = sorted(
            path for path in self.corpus_root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        for path in candidates:
            relative = path.relative_to(self.corpus_root)
            relative_path = relative.as_posix()
            stat = path.stat()
            category = relative.parts[0] if len(relative.parts) > 1 else "uncategorized"
            if self.categories and category not in self.categories:
                continue
            scanned[relative_path] = ScannedPDF(
                relative_path=relative_path,
                absolute_path=path,
                sha256=self._sha256(path),
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                category=category,
            )
        return scanned

    def load(self) -> CorpusSnapshot:
        if not self.manifest_path.exists():
            return CorpusSnapshot(
                self.version_for({}, self.preprocessing_version),
                {},
                preprocessing_version=self.preprocessing_version,
                exists=False,
            )

        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestValidationError(f"cannot read manifest: {exc}") from exc

        if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ManifestValidationError(
                f"unsupported manifest schema: {payload.get('schema_version')}"
            )
        entries = {
            path: ManifestEntry.from_dict(value)
            for path, value in dict(payload.get("files") or {}).items()
        }
        mismatched_paths = [
            path for path, entry in entries.items() if path != entry.relative_path
        ]
        if mismatched_paths:
            raise ManifestValidationError(
                f"manifest keys disagree with relative_path: {mismatched_paths}"
            )
        # Manifests created before PB5R1 have no preprocessing_version. Keep
        # their old corpus hash readable, then let diff() invalidate every
        # existing PDF exactly once under the new parser.
        preprocessing_version = payload.get("preprocessing_version")
        if preprocessing_version is not None:
            preprocessing_version = str(preprocessing_version)
            if not preprocessing_version.strip():
                raise ManifestValidationError("manifest preprocessing_version is empty")
        expected_version = self.version_for(entries, preprocessing_version)
        if payload.get("corpus_version") != expected_version:
            raise ManifestValidationError(
                "manifest corpus_version does not match its file hashes"
            )
        return CorpusSnapshot(expected_version, entries, preprocessing_version)

    def diff(
        self,
        previous: CorpusSnapshot,
        scanned: Mapping[str, ScannedPDF],
    ) -> CorpusChanges:
        old_paths = set(previous.entries)
        new_paths = set(scanned)
        shared = old_paths & new_paths
        parser_changed = (
            previous.exists
            and previous.preprocessing_version != self.preprocessing_version
        )
        modified = {
            path
            for path in shared
            if parser_changed or previous.entries[path].sha256 != scanned[path].sha256
        }
        return CorpusChanges(
            added=tuple(sorted(new_paths - old_paths)),
            modified=tuple(sorted(modified)),
            deleted=tuple(sorted(old_paths - new_paths)),
            unchanged=tuple(sorted(shared - modified)),
        )

    def snapshot_from_scan(
        self,
        scanned: Mapping[str, ScannedPDF],
        previous: Optional[CorpusSnapshot] = None,
        enrichments: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> CorpusSnapshot:
        enrichments = enrichments or {}
        entries: Dict[str, ManifestEntry] = {}
        for path, item in sorted(scanned.items()):
            enrichment = dict(enrichments.get(path) or {})
            old = previous.entries.get(path) if previous else None
            same_content = (
                old is not None
                and old.sha256 == item.sha256
                and previous is not None
                and previous.preprocessing_version == self.preprocessing_version
            )
            metadata_sources = enrichment.get(
                "metadata_sources", old.metadata_sources if same_content else {}
            )
            chunk_counts = enrichment.get(
                "chunk_counts", old.chunk_counts if same_content else {}
            )
            entries[path] = ManifestEntry(
                relative_path=path,
                sha256=item.sha256,
                size_bytes=item.size_bytes,
                mtime_ns=item.mtime_ns,
                category=item.category,
                paper_id=str(enrichment.get("paper_id") or item.paper_id),
                metadata_sources=dict(metadata_sources),
                chunk_counts={key: int(value) for key, value in dict(chunk_counts).items()},
            )
        return CorpusSnapshot(
            self.version_for(entries, self.preprocessing_version),
            entries,
            preprocessing_version=self.preprocessing_version,
        )

    def save(self, snapshot: CorpusSnapshot) -> bool:
        if snapshot.preprocessing_version != self.preprocessing_version:
            raise ManifestValidationError(
                "refusing to save a snapshot for a different preprocessing_version"
            )
        expected_version = self.version_for(
            snapshot.entries,
            snapshot.preprocessing_version,
        )
        if snapshot.corpus_version != expected_version:
            raise ManifestValidationError(
                "refusing to save a snapshot with an invalid corpus_version"
            )
        rendered = self.render(snapshot)
        if self.manifest_path.exists():
            try:
                if self.manifest_path.read_text(encoding="utf-8") == rendered:
                    return False
            except OSError:
                pass

        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        try:
            temporary.replace(self.manifest_path)
        except PermissionError:
            # Legacy compatibility path only. The PB8 official pipeline writes
            # this manifest inside the atomically switched index directory.
            self.manifest_path.write_text(rendered, encoding="utf-8")
            temporary.unlink(missing_ok=True)
        return True

    def render(self, snapshot: CorpusSnapshot) -> str:
        """Validate and serialize a snapshot for an atomic index sidecar."""
        if snapshot.preprocessing_version != self.preprocessing_version:
            raise ManifestValidationError(
                "refusing to render a snapshot for a different preprocessing_version"
            )
        expected_version = self.version_for(
            snapshot.entries,
            snapshot.preprocessing_version,
        )
        if snapshot.corpus_version != expected_version:
            raise ManifestValidationError(
                "refusing to render a snapshot with an invalid corpus_version"
            )
        payload = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "corpus_version": snapshot.corpus_version,
            "preprocessing_version": snapshot.preprocessing_version,
            "files": {
                path: entry.to_dict()
                for path, entry in sorted(snapshot.entries.items())
            },
        }
        return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    @staticmethod
    def version_for(
        entries: Mapping[str, Any],
        preprocessing_version: Optional[str] = None,
    ) -> str:
        identity = [
            {
                "relative_path": path,
                "sha256": entry.sha256,
            }
            for path, entry in sorted(entries.items())
        ]
        # Preserve the historical hash for old manifests that did not record a
        # parser version. New snapshots bind the index version to both source
        # bytes and preprocessing semantics.
        if preprocessing_version is not None:
            identity.append({"preprocessing_version": preprocessing_version})
        canonical = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"corpus-{digest[:16]}"

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


DocumentPreparer = Callable[[Path, str], Document]


class IncrementalCorpusUpdater:
    """Legacy adapter retained for isolated M3 tests and older callers.

    The official full/incremental entrypoint is ``OfflineIngestionPipeline``;
    it adds the complete signature, shared index/manifest switch, task state,
    resume cache and last-good recovery that this compatibility helper lacks.
    """

    def __init__(
        self,
        manifest: CorpusManifest,
        index_module: Any,
        prepare_document: Optional[DocumentPreparer] = None,
        chunker: Optional[DocumentChunker] = None,
    ):
        self.manifest = manifest
        self.index_module = index_module
        self.prepare_document = prepare_document or self._prepare_default
        self.chunker = chunker or DocumentChunker()
        self.metadata_resolver = CanonicalMetadataResolver(self.manifest.corpus_root)

    def apply(self, persist_indices: bool = True) -> IncrementalUpdateResult:
        previous = self.manifest.load()
        scanned = self.manifest.scan()
        changes = self.manifest.diff(previous, scanned)

        if not previous.exists and self._has_indexed_vectors():
            raise ManifestValidationError(
                "existing indices have no manifest baseline; perform a compatible full rebuild"
            )

        if not changes.has_changes:
            snapshot = self.manifest.snapshot_from_scan(scanned, previous=previous)
            written = self.manifest.save(snapshot) if not previous.exists else False
            return IncrementalUpdateResult(changes, snapshot.corpus_version, (), {}, written)

        remove_ids = {
            previous.entries[path].paper_id
            for path in changes.deleted + changes.modified
            if path in previous.entries
        }
        # Also remove deterministic new IDs. This makes a retry safe if indices
        # were saved but the manifest commit failed in an earlier process.
        remove_ids.update(scanned[path].paper_id for path in changes.added + changes.modified)
        enrichments: Dict[str, Mapping[str, Any]] = {}
        added_chunk_counts = {name: 0 for name in ("abstract_keywords", "paragraph", "section")}
        prepared_chunks: Dict[str, Mapping[str, Any]] = {}
        for path in changes.added + changes.modified:
            scanned_pdf = scanned[path]
            document = self.prepare_document(scanned_pdf.absolute_path, scanned_pdf.category)
            self._bind_scanned_identity(document, scanned_pdf)
            chunks = self.chunker.chunk(document)
            prepared_chunks[path] = chunks
            enrichments[path] = {
                "paper_id": document.metadata["paper_id"],
                "metadata_sources": dict(document.metadata.get("metadata_sources") or {}),
                "chunk_counts": {name: len(group) for name, group in chunks.items()},
            }

        # Parse and chunk every changed document before mutating any index. A bad
        # PDF therefore cannot remove the last known-good evidence in memory.
        self.index_module.delete_papers(remove_ids)
        for path in changes.added + changes.modified:
            chunks = prepared_chunks[path]
            if hasattr(self.index_module, "upsert_chunk_groups"):
                self.index_module.upsert_chunk_groups(dict(chunks))
                for index_type, group in chunks.items():
                    added_chunk_counts[index_type] += len(group)
            else:  # Explicit compatibility path for older index adapters.
                for index_type, group in chunks.items():
                    if group:
                        self.index_module.upsert_chunks(group, index_type)
                        added_chunk_counts[index_type] += len(group)

        if persist_indices:
            self.index_module.save_index()

        snapshot = self.manifest.snapshot_from_scan(
            scanned,
            previous=previous,
            enrichments=enrichments,
        )
        written = self.manifest.save(snapshot)
        return IncrementalUpdateResult(
            changes=changes,
            corpus_version=snapshot.corpus_version,
            removed_paper_ids=tuple(sorted(remove_ids)),
            added_chunk_counts=added_chunk_counts,
            manifest_written=written,
        )

    def _prepare_default(self, path: Path, category: str) -> Document:
        document = PDFLoader(category=category).load(path)
        self.metadata_resolver.enrich(document)
        # RAGFlow's general ingestion template keeps optional LLM extraction
        # disabled.  An API key in the shell must never change offline output.
        CoreInfoExtractor(use_llm=False).extract(document)
        return document

    def _has_indexed_vectors(self) -> bool:
        indices = getattr(self.index_module, "_indices", {})
        return any(
            index is not None and getattr(getattr(index, "index", None), "ntotal", 0) > 0
            for index in indices.values()
        )

    def _bind_scanned_identity(self, document: Document, scanned: ScannedPDF) -> None:
        actual_hash = document.metadata.get("document_hash")
        if actual_hash and actual_hash != scanned.sha256:
            raise ManifestValidationError(
                f"prepared document hash differs from scanned file: {scanned.relative_path}"
            )
        document.metadata["document_hash"] = scanned.sha256
        document.metadata["paper_id"] = scanned.paper_id
        document.metadata["corpus_relative_path"] = scanned.relative_path
        document.metadata["category"] = scanned.category
