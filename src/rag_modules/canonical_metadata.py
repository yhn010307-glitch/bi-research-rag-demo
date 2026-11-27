"""Deterministic canonical paper metadata resolution for every ingest path."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional

from langchain_core.documents import Document


DEFAULT_OVERRIDES = (
    Path(__file__).resolve().parents[2] / "config" / "canonical_metadata_overrides.json"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_doi(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    return text.rstrip(".,;:)]}") or None


def doi_from_filename(filename: str) -> Optional[str]:
    # PDFLoader stores ``filename`` without the .pdf suffix.  Calling
    # Path.stem again would incorrectly strip the final DOI component (for
    # example ``.161214``) as if it were a file extension.
    stem = Path(filename).name
    if stem.lower().endswith(".pdf"):
        stem = stem[:-4]
    if not stem.lower().startswith("10.") or "_" not in stem:
        return None
    return normalize_doi(stem.replace("_", "/", 1))


class CanonicalMetadataResolver:
    """Apply local CrossRef cache and reviewed overrides without network calls."""

    def __init__(
        self,
        corpus_root: Path,
        *,
        metadata_cache: Optional[Path] = None,
        overrides: Optional[Path] = DEFAULT_OVERRIDES,
    ):
        self.corpus_root = Path(corpus_root)
        self.cache_path = metadata_cache or self.corpus_root / "metadata_cache.json"
        self.overrides_path = overrides
        self.cache_sha256: Optional[str] = None
        self.overrides_sha256: Optional[str] = None
        self.records: dict[str, Mapping[str, Any]] = {}
        self.overrides: dict[str, Mapping[str, Any]] = {}
        self.enriched_documents = 0
        self.enriched_fields: Counter[str] = Counter()
        if self.cache_path and self.cache_path.is_file():
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self.cache_sha256 = _sha256(self.cache_path)
            self.records = {
                doi: value
                for raw_doi, value in payload.items()
                if (doi := normalize_doi(raw_doi))
                and isinstance(value, dict)
                and value.get("found")
            }
        if self.overrides_path and self.overrides_path.is_file():
            payload = json.loads(self.overrides_path.read_text(encoding="utf-8"))
            self.overrides_sha256 = _sha256(self.overrides_path)
            self.overrides = {
                str(item["paper_id"]): item
                for item in payload.get("records", [])
            }

    def enrich(self, document: Document) -> bool:
        metadata = document.metadata
        changed = False
        sources = dict(metadata.get("metadata_sources") or {})

        filename_doi = doi_from_filename(str(metadata.get("filename") or ""))
        metadata_doi = normalize_doi(metadata.get("doi"))
        doi = filename_doi or metadata_doi
        if doi and doi != metadata_doi:
            metadata["doi"] = doi
            metadata["doi_source"] = "filename_doi"
            sources["doi"] = "filename_doi"
            self.enriched_fields["doi"] += 1
            changed = True

        record = self.records.get(doi or "")
        if record:
            for field in ("title", "journal", "volume", "issue", "pages"):
                value = record.get(field)
                if value not in (None, "") and metadata.get(field) != value:
                    metadata[field] = value
                    if field == "title":
                        metadata["title_source"] = "crossref_cache"
                        sources["title"] = "crossref_cache"
                    self.enriched_fields[field] += 1
                    changed = True
            if record.get("author") and not metadata.get("authors"):
                authors = [
                    value.strip()
                    for value in str(record["author"]).split(",")
                    if value.strip()
                ]
                metadata["authors"] = authors
                metadata["author"] = str(record["author"])
                metadata["authors_source"] = "crossref_cache"
                sources["authors"] = "crossref_cache"
                self.enriched_fields["authors"] += 1
                changed = True
            if record.get("year") and metadata.get("year") != int(record["year"]):
                metadata["year"] = int(record["year"])
                metadata["year_source"] = "crossref_cache"
                sources["year"] = "crossref_cache"
                self.enriched_fields["year"] += 1
                changed = True

        override = self.overrides.get(str(metadata.get("paper_id") or ""))
        if override:
            for field in ("doi", "title"):
                value = override.get(field)
                if value and metadata.get(field) != value:
                    metadata[field] = value
                    source = str(override["source"])
                    metadata[f"{field}_source"] = source
                    sources[field] = source
                    self.enriched_fields[field] += 1
                    changed = True

        metadata["metadata_sources"] = sources
        if changed:
            self.enriched_documents += 1
        return changed
