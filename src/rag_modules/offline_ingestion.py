"""One stateful, RAGFlow-ordered entrypoint for full and incremental ingestion."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from langchain_core.documents import Document

from ..config import BIResearchConfig
from .canonical_metadata import CanonicalMetadataResolver
from .corpus_manifest import (
    CorpusChanges,
    CorpusManifest,
    CorpusSnapshot,
    IncrementalUpdateResult,
    ScannedPDF,
)
from .data_preparation import (
    METADATA_RULE_VERSION,
    RAGFLOW_CHUNKING_VERSION,
    Chunk,
    CoreInfoExtractor,
    DocumentChunker,
    PDFLoader,
)
from .index_construction import IndexConstructionModule
from .pdf_preprocessing import PIPELINE_VERSION


PrepareDocument = Callable[[Path, str], Document]


def offline_pipeline_signature(
    config: BIResearchConfig,
    index_module: IndexConstructionModule,
    categories: Optional[Tuple[str, ...]] = None,
) -> str:
    """Bind every offline result-affecting component to one stable identity."""
    spec = index_module.engine_spec
    identity = {
        "pdf_parser": PIPELINE_VERSION,
        "chunker": RAGFLOW_CHUNKING_VERSION,
        "chunk_token_cap": 512,
        "chunking_config": {
            "paragraph_min_size": config.chunking.paragraph_min_size,
            "paragraph_max_size": config.chunking.paragraph_max_size,
            "section_min_size": config.chunking.section_min_size,
            "section_max_size": config.chunking.section_max_size,
            "overlap_size": config.chunking.overlap_size,
        },
        "metadata_rules": METADATA_RULE_VERSION,
        "optional_llm_extractor": "disabled",
        "categories": sorted(categories or tuple(config.data.categories)),
        "embedding": {
            "id": spec.embedding_id,
            "revision": spec.embedding_revision,
            "fingerprint": spec.embedding_fingerprint,
            "dimension": spec.dimension,
            "title_weight": spec.title_weight,
        },
    }
    canonical = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "offline-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class OfflineIngestionResult:
    update: IncrementalUpdateResult
    index_module: IndexConstructionModule
    full_rebuild: bool
    parsed_paths: Tuple[str, ...]
    cache_hits: Tuple[str, ...]
    physical_document_count: int


class OfflineIngestionPipeline:
    """File -> Parser -> Chunker -> disabled Extractor -> Tokenizer/Index.

    The active index directory and its corpus manifest are switched together.
    Prepared per-document chunks survive a later document failure, so a retry
    resumes from the first uncached document instead of re-parsing successes.
    """

    def __init__(
        self,
        config: BIResearchConfig,
        index_module: IndexConstructionModule,
        *,
        prepare_document: Optional[PrepareDocument] = None,
        chunker: Optional[DocumentChunker] = None,
        categories: Optional[Tuple[str, ...]] = None,
    ):
        self.config = config
        self.index_module = index_module
        self.categories = tuple(categories or tuple(config.data.categories))
        if set(self.categories) != set(config.data.categories):
            raise ValueError(
                "A shared index cannot be rebuilt from only a category subset; "
                "create a separate knowledge-base config for that category."
            )
        self.signature = offline_pipeline_signature(config, index_module, self.categories)
        self.active_index_path = (
            config.index.index_dir / config.index.unified_index_name
        )
        self.manifest = CorpusManifest(
            corpus_root=config.data.data_dir,
            manifest_path=self.active_index_path / config.index.manifest_name,
            preprocessing_version=self.signature,
            categories=self.categories,
        )
        self.task_path = config.index.index_dir / "offline_ingestion_tasks.json"
        self.cache_dir = config.index.index_dir / "offline_prepared_cache"
        self.prepare_document = prepare_document or self._prepare_default
        self.chunker = chunker or DocumentChunker(config.chunking)
        self.metadata_resolver = CanonicalMetadataResolver(config.data.data_dir)
        self._attempts = self._load_attempt_counts()

    def run(self, *, force_rebuild: bool = False) -> OfflineIngestionResult:
        scanned = self.manifest.scan()
        previous = self.manifest.load()
        loaded = False if force_rebuild else bool(self.index_module.load_index())
        full_rebuild = force_rebuild or not loaded or not previous.exists

        if full_rebuild:
            empty = CorpusSnapshot(
                self.manifest.version_for({}, self.signature),
                {},
                preprocessing_version=self.signature,
                exists=False,
            )
            changes = CorpusChanges(added=tuple(sorted(scanned)))
            base_snapshot = empty
            working = self._fresh_index_module()
        else:
            changes = self.manifest.diff(previous, scanned)
            base_snapshot = previous
            working = self.index_module

        if not changes.has_changes:
            update = IncrementalUpdateResult(
                changes=changes,
                corpus_version=previous.corpus_version,
                removed_paper_ids=(),
                added_chunk_counts={name: 0 for name in working.INDEX_TYPES},
                manifest_written=False,
            )
            self._write_task_state("completed_noop", scanned, changes, {}, None)
            return OfflineIngestionResult(
                update=update,
                index_module=working,
                full_rebuild=False,
                parsed_paths=(),
                cache_hits=(),
                physical_document_count=self._physical_count(working),
            )

        prepared: Dict[str, Mapping[str, Any]] = {}
        parsed_paths = []
        cache_hits = []
        target_paths = changes.added + changes.modified
        self._write_task_state("preparing", scanned, changes, {}, None)
        try:
            for relative_path in target_paths:
                item = scanned[relative_path]
                cached = self._load_prepared_cache(item)
                if cached is None:
                    self._attempts[relative_path] = self._attempts.get(relative_path, 0) + 1
                    cached = self._prepare_one(item)
                    self._save_prepared_cache(item, cached)
                    parsed_paths.append(relative_path)
                else:
                    cache_hits.append(relative_path)
                prepared[relative_path] = cached
                self._write_task_state("preparing", scanned, changes, prepared, None)
        except Exception as exc:
            self._write_task_state(
                "failed", scanned, changes, prepared, exc, failed_path=relative_path
            )
            raise

        removed_ids = {
            base_snapshot.entries[path].paper_id
            for path in changes.deleted + changes.modified
            if path in base_snapshot.entries
        }
        removed_ids.update(
            scanned[path].paper_id for path in changes.added + changes.modified
        )
        added_counts = {name: 0 for name in working.INDEX_TYPES}
        enrichments: Dict[str, Mapping[str, Any]] = {}
        try:
            working.delete_papers(removed_ids)
            for relative_path in target_paths:
                record = prepared[relative_path]
                groups = record["chunks"]
                working.upsert_chunk_groups(groups)
                for name, values in groups.items():
                    added_counts[name] += len(values)
                enrichments[relative_path] = {
                    "paper_id": record["paper_id"],
                    "metadata_sources": record["metadata_sources"],
                    "chunk_counts": record["chunk_counts"],
                }

            snapshot = self.manifest.snapshot_from_scan(
                scanned,
                previous=None if full_rebuild else base_snapshot,
                enrichments=enrichments,
            )
            rendered_manifest = self.manifest.render(snapshot)
            working.save_index(
                extra_files={self.config.index.manifest_name: rendered_manifest}
            )
        except Exception as exc:
            # save_local keeps/restores the last-good on-disk directory. Reload
            # it so the running process also continues serving the old index.
            if not full_rebuild:
                self.index_module.load_index()
            self._write_task_state("failed", scanned, changes, prepared, exc)
            raise

        self.index_module = working
        self._write_task_state("completed", scanned, changes, prepared, None)
        update = IncrementalUpdateResult(
            changes=changes,
            corpus_version=snapshot.corpus_version,
            removed_paper_ids=tuple(sorted(removed_ids)),
            added_chunk_counts=added_counts,
            manifest_written=True,
        )
        return OfflineIngestionResult(
            update=update,
            index_module=working,
            full_rebuild=full_rebuild,
            parsed_paths=tuple(parsed_paths),
            cache_hits=tuple(cache_hits),
            physical_document_count=self._physical_count(working),
        )

    def _prepare_default(self, path: Path, category: str) -> Document:
        document = PDFLoader(category=category).load(path)
        self.metadata_resolver.enrich(document)
        CoreInfoExtractor(use_llm=False).extract(document)
        return document

    def _prepare_one(self, item: ScannedPDF) -> Mapping[str, Any]:
        document = self.prepare_document(item.absolute_path, item.category)
        actual_hash = document.metadata.get("document_hash")
        if actual_hash and actual_hash != item.sha256:
            raise ValueError(
                f"Prepared document hash differs from scanned file: {item.relative_path}"
            )
        document.metadata.update(
            {
                "document_hash": item.sha256,
                "paper_id": item.paper_id,
                "doc_id": item.paper_id,
                "corpus_relative_path": item.relative_path,
                "category": item.category,
            }
        )
        chunks = self.chunker.chunk(document)
        return {
            "paper_id": item.paper_id,
            "metadata_sources": dict(document.metadata.get("metadata_sources") or {}),
            "chunk_counts": {name: len(values) for name, values in chunks.items()},
            "chunks": chunks,
        }

    def _fresh_index_module(self) -> IndexConstructionModule:
        fresh = IndexConstructionModule(
            embedding_config=self.index_module.embedding_config,
            index_config=self.index_module.index_config,
        )
        if self.index_module._embedding_model is not None:
            fresh._embedding_model = self.index_module._embedding_model
        return fresh

    def _cache_path(self, item: ScannedPDF) -> Path:
        identity = f"{self.signature}\0{item.relative_path}\0{item.sha256}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _load_prepared_cache(self, item: ScannedPDF) -> Optional[Mapping[str, Any]]:
        path = self._cache_path(item)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (
            payload.get("pipeline_signature") != self.signature
            or payload.get("relative_path") != item.relative_path
            or payload.get("sha256") != item.sha256
        ):
            return None
        try:
            groups = {
                name: [
                    Chunk(
                        content=value["content"],
                        chunk_id=value["chunk_id"],
                        chunk_type=value["chunk_type"],
                        metadata=dict(value["metadata"]),
                    )
                    for value in values
                ]
                for name, values in dict(payload["chunks"]).items()
            }
        except (KeyError, TypeError, ValueError):
            return None
        return {
            "paper_id": payload["paper_id"],
            "metadata_sources": dict(payload.get("metadata_sources") or {}),
            "chunk_counts": {name: len(values) for name, values in groups.items()},
            "chunks": groups,
        }

    def _save_prepared_cache(self, item: ScannedPDF, record: Mapping[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "pipeline_signature": self.signature,
            "relative_path": item.relative_path,
            "sha256": item.sha256,
            "paper_id": record["paper_id"],
            "metadata_sources": record["metadata_sources"],
            "chunks": {
                name: [
                    {
                        "content": chunk.content,
                        "chunk_id": chunk.chunk_id,
                        "chunk_type": chunk.chunk_type,
                        "metadata": chunk.metadata,
                    }
                    for chunk in values
                ]
                for name, values in record["chunks"].items()
            },
        }
        target = self._cache_path(item)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)

    def _write_task_state(
        self,
        status: str,
        scanned: Mapping[str, ScannedPDF],
        changes: CorpusChanges,
        prepared: Mapping[str, Mapping[str, Any]],
        error: Optional[Exception],
        failed_path: Optional[str] = None,
    ) -> None:
        targets = set(changes.added + changes.modified)
        documents = {}
        for path in sorted(set(scanned) | set(changes.deleted)):
            if path in changes.deleted:
                document_status = "deleted"
                sha256 = None
                paper_id = None
            else:
                item = scanned[path]
                sha256 = item.sha256
                paper_id = item.paper_id
                if path in prepared:
                    document_status = "succeeded" if status == "completed" else "prepared"
                elif path == failed_path:
                    document_status = "failed"
                elif path in targets:
                    document_status = "pending"
                else:
                    document_status = "unchanged"
            documents[path] = {
                "status": document_status,
                "sha256": sha256,
                "doc_id": paper_id,
                "attempts": self._attempts.get(path, 0),
            }
        payload = {
            "schema_version": 1,
            "pipeline_signature": self.signature,
            "status": status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "changes": {
                "added": list(changes.added),
                "modified": list(changes.modified),
                "deleted": list(changes.deleted),
                "unchanged": list(changes.unchanged),
            },
            "documents": documents,
            "error": None
            if error is None
            else {"type": type(error).__name__, "message": str(error)[:1000]},
        }
        self.task_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.task_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            temporary.replace(self.task_path)
        except PermissionError:
            # Some Windows sandbox/AV layers deny replacement of an existing
            # JSON file. Task state is diagnostic rather than the commit
            # boundary, so preserve availability with a direct rewrite.
            self.task_path.write_text(
                temporary.read_text(encoding="utf-8"), encoding="utf-8"
            )
            temporary.unlink(missing_ok=True)

    def _load_attempt_counts(self) -> Dict[str, int]:
        if not self.task_path.exists():
            return {}
        try:
            payload = json.loads(self.task_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if payload.get("pipeline_signature") != self.signature:
            return {}
        return {
            str(path): int(record.get("attempts") or 0)
            for path, record in dict(payload.get("documents") or {}).items()
        }

    @staticmethod
    def _physical_count(index_module: IndexConstructionModule) -> int:
        return 0 if index_module._engine is None else index_module._engine.document_count
