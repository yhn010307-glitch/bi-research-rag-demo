"""Opt-in PDF verification view; no ingestion/index/query/model changes.

Uses the ingestion parser on the SAME hash-checked PDF and registered pages.
The frozen exact matching/Context/schema/semantic non-approval rules stay intact.
"""
from dataclasses import replace
import hashlib
from pathlib import Path

from .citation_binding import CitationBindingError, CitationBundle, bind_cited_answer


METHOD = "same_pdf_pymupdf_text_exact_v1"


def build_verified_view(bundle: CitationBundle, cache=None) -> dict:
    import fitz
    cache = {} if cache is None else cache
    page_texts = []
    for key, record in bundle.sources:
        record.validate()
        path = Path(record.pdf_path)
        stat = path.stat()
        file_key = (str(path), record.pdf_sha256, stat.st_size, stat.st_mtime_ns)
        if file_key not in cache:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != record.pdf_sha256:
                raise CitationBindingError("Same source PDF byte hash required")
            cache[file_key] = (data, {})
        data, pages = cache[file_key]
        needed = range(record.pdf_page_start, record.pdf_page_end + 1)
        if any(n not in pages for n in needed):
            with fitz.open(stream=data, filetype="pdf") as document:
                if record.pdf_page_end > len(document):
                    raise CitationBindingError("Registered PDF page out of range")
                for n in needed:
                    if n not in pages:
                        # Same get_text default as PDFLoader, no source rewriting.
                        pages[n] = document[n-1].get_text()
        page_texts.append((key, "\n".join(pages[n] for n in needed)))
    verified = replace(bundle, page_texts=tuple(page_texts))
    return {"schema_version":1,"method":METHOD,"pymupdf_version":fitz.VersionBind,
            "original_bundle_sha256":bundle.fingerprint,
            "verification_bundle":verified.to_dict()}


def verification_bundle(original: CitationBundle, view: dict) -> CitationBundle:
    if view.get("method") != METHOD or view.get("original_bundle_sha256") != original.fingerprint:
        raise CitationBindingError("Verification view belongs to another source bundle")
    verified = CitationBundle.from_dict(view["verification_bundle"])
    if (verified.context != original.context or verified.sources != original.sources
            or verified.evidence_body_sha256 != original.evidence_body_sha256
            or verified.legacy_context_sha256 != original.legacy_context_sha256
            or [k for k,_ in verified.page_texts] != [k for k,_ in original.sources]):
        raise CitationBindingError("Only source PDF verification text may differ")
    return verified


def bind_with_verified_view(raw: str, original: CitationBundle, view: dict) -> dict:
    verified = verification_bundle(original, view)
    # Deliberately reuse the unchanged v1 predicate; no fuzzy text comparison.
    result = bind_cited_answer(raw, verified)
    result.update(model_context_bundle_sha256=original.fingerprint,
                  verification_method=METHOD, pymupdf_version=view["pymupdf_version"],
                  rag_pipeline_layer="post_generation_citation_source_locator")
    return result
