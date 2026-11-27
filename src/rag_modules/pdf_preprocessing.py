"""Deterministic scholarly-PDF preprocessing in the pinned RAGFlow stage order.

This module does not copy RAGFlow code.  It mirrors the architecture and the
ordering constraints of RAGFlow v1.0.0-rc2 (ac29b4b) with PyMuPDF-native,
auditable stages suitable for this project:

page extraction / OCR fallback -> layout blocks -> columns -> dedup/watermark
-> header/footer / TOC -> reading order -> dehyphenation -> vertical merge
-> table/figure replacement -> positioned sections.

Every destructive decision creates a receipt.  Every surviving section keeps
its page span, bounding box and source block ids.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import math
import multiprocessing
from pathlib import Path
import re
from statistics import median
from typing import Any, Iterable, Optional, Sequence

import fitz


PIPELINE_VERSION = "pb5r1_ragflow_ordered_v1"
LIGATURE_MAP = str.maketrans({
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
    "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st",
})
BROKEN_HYPHENS = "-‐‑⁃\u00ad\ufffd"
HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?\s+)?(?:abstract|introduction|background|"
    r"materials?(?:\s+and\s+methods?)?|methods?|methodology|results?|findings?|"
    r"discussion|conclusions?|references?|bibliography|acknowledg(?:e)?ments?|"
    r"摘要|引言|背景|方法|结果|讨论|结论|参考文献)\s*$",
    re.I,
)
CAPTION_RE = re.compile(r"^(?:fig(?:ure)?|table|图|表)\s*\d+[.:：]?", re.I)
TOC_HEADING_RE = re.compile(r"^(?:table\s+of\s+contents|contents|目录)\s*$", re.I | re.M)
TOC_ENTRY_RE = re.compile(r"(?m)^.{2,100}(?:\.{3,}|…{2,}|\s{3,})\s*[ivxlcdm\d０-９]+\s*$", re.I)


def _table_document_worker(
    pdf_path: str,
    start_page_index: int,
    stop_page_index: int,
    connection: Any,
) -> None:
    """Extract serializable table payloads in an independently killable worker."""
    try:
        with fitz.open(pdf_path) as document:
            for page_index in range(start_page_index, stop_page_index):
                try:
                    finder = document[page_index].find_tables()
                    tables = []
                    for table in getattr(finder, "tables", []) or []:
                        tables.append({
                            "bbox": [float(value) for value in table.bbox],
                            "rows": table.extract(),
                        })
                    connection.send({
                        "page": page_index + 1,
                        "tables": tables,
                        "error": None,
                    })
                except Exception as exc:
                    connection.send({
                        "page": page_index + 1,
                        "tables": [],
                        "error": f"{type(exc).__name__}: {exc}",
                    })
    finally:
        connection.close()


def _clean_space(text: str) -> str:
    return " ".join(text.replace("\x00", "").split()).strip()


def _normal_running_text(text: str) -> str:
    value = _clean_space(text).casefold().replace("—", "-").replace("–", "-").replace("－", "-")
    return re.sub(r"[0-9０-９]+", "#", value)


def _nonspace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _rect_union(rects: Iterable[Sequence[float]]) -> tuple[float, float, float, float]:
    rows = [tuple(map(float, rect)) for rect in rects]
    if not rows:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        min(row[0] for row in rows), min(row[1] for row in rows),
        max(row[2] for row in rows), max(row[3] for row in rows),
    )


def _intersection_ratio(inner: Sequence[float], outer: Sequence[float]) -> float:
    a, b = fitz.Rect(inner), fitz.Rect(outer)
    intersection = a & b
    area = max(a.get_area(), 1e-9)
    return max(0.0, intersection.get_area()) / area


@dataclass
class PDFBlock:
    block_id: str
    page: int
    bbox: tuple[float, float, float, float]
    text: str
    raw_text: str
    kind: str = "text"
    layout_type: str = "text"
    column_id: int = 0
    font_size: float = 0.0
    bold: bool = False
    is_ocr: bool = False
    source_ids: list[str] = field(default_factory=list)
    page_end: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.source_ids:
            self.source_ids = [self.block_id]
        if self.page_end is None:
            self.page_end = self.page

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    def as_section(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "layout_type": self.layout_type,
            "page_start": self.page,
            "page_end": self.page_end,
            "bbox": [round(value, 3) for value in self.bbox],
            "column_id": self.column_id,
            "source_block_ids": list(self.source_ids),
            "ocr": self.is_ocr,
        }


@dataclass
class TableRegion:
    page: int
    bbox: tuple[float, float, float, float]
    markdown: str
    table_id: str


@dataclass
class PageState:
    page: int
    width: float
    height: float
    blocks: list[PDFBlock]
    tables: list[TableRegion] = field(default_factory=list)
    figures: list[tuple[float, float, float, float]] = field(default_factory=list)
    used_ocr: bool = False
    ocr_error: Optional[str] = None
    raw_text_sha256: str = ""
    raw_block_count: int = 0
    table_error: Optional[str] = None


@dataclass(frozen=True)
class PDFPreprocessingConfig:
    enable_ocr_fallback: bool = True
    ocr_dpi: int = 300
    min_embedded_nonspace_chars: int = 20
    max_replacement_ratio: float = 0.08
    remove_header_footer: bool = True
    remove_toc: bool = True
    detect_tables: bool = True
    table_page_timeout_seconds: float = 20.0
    normalize_ligatures: bool = True
    header_footer_band_fraction: float = 0.12
    header_footer_min_page_fraction: float = 0.50
    watermark_min_occurrences: int = 4


@dataclass
class PDFPreprocessingResult:
    text: str
    sections: list[dict[str, Any]]
    receipts: list[dict[str, Any]]
    diagnostics: dict[str, Any]

    @property
    def structure_sha256(self) -> str:
        payload = "\n".join(
            f"{row['page_start']}|{row['page_end']}|{row['bbox']}|{row['layout_type']}|{row['text']}"
            for row in self.sections
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RAGFlowOrderedPDFPreprocessor:
    """Geometry-aware PDF parser following RAGFlow's document-stage order."""

    STAGES = (
        "page_quality_and_ocr",
        "layout_blocks",
        "assign_columns",
        "dedup_and_watermark",
        "remove_header_footer",
        "remove_toc",
        "text_merge",
        "final_reading_order",
        "dehyphenate",
        "vertical_merge",
        "tables_figures_sections",
    )

    def __init__(self, config: Optional[PDFPreprocessingConfig] = None):
        self.config = config or PDFPreprocessingConfig()

    def process(self, doc: fitz.Document) -> PDFPreprocessingResult:
        receipts: list[dict[str, Any]] = []
        pages = [self._extract_page(page, index + 1) for index, page in enumerate(doc)]
        if self.config.detect_tables:
            self._extract_tables_document(doc, pages)

        self._assign_columns_document(pages)
        for page in pages:
            page.blocks = self._deduplicate(page.blocks, receipts)
            page.blocks = self._filter_watermarks(page.blocks, receipts)
        if self.config.remove_header_footer:
            self._remove_header_footer(pages, receipts)
        if self.config.remove_toc:
            self._remove_toc_pages(doc, pages, receipts)

        final_blocks: list[PDFBlock] = []
        for page in pages:
            ordered = self._reading_order(page)
            dehyphenated = self._dehyphenate(ordered, receipts)
            merged = self._vertical_merge(dehyphenated)
            structured = self._replace_tables_and_figures(page, merged, receipts)
            final_blocks.extend(structured)

        sections = [block.as_section() for block in final_blocks if block.text.strip() or block.layout_type == "figure"]
        text = self._render_text(final_blocks)
        stage_counts = Counter(receipt["reason"] for receipt in receipts)
        diagnostics = {
            "version": PIPELINE_VERSION,
            "stages": list(self.STAGES),
            "pages": len(pages),
            "input_blocks": sum(page.raw_block_count for page in pages),
            "output_sections": len(sections),
            "text_sections": sum(bool(row["text"].strip()) for row in sections),
            "figure_sections": sum(row["layout_type"] == "figure" for row in sections),
            "table_sections": sum(row["layout_type"] == "table" for row in sections),
            "table_failures": [
                {"page": page.page, "error": page.table_error}
                for page in pages if page.table_error
            ],
            "ocr_pages": [page.page for page in pages if page.used_ocr],
            "ocr_failures": [{"page": page.page, "error": page.ocr_error} for page in pages if page.ocr_error],
            "removal_receipts": len(receipts),
            "receipt_counts": dict(sorted(stage_counts.items())),
            "page_raw_text_sha256": {str(page.page): page.raw_text_sha256 for page in pages},
        }
        result = PDFPreprocessingResult(text=text, sections=sections, receipts=receipts, diagnostics=diagnostics)
        result.diagnostics["structure_sha256"] = result.structure_sha256
        result.diagnostics["rendered_text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return result

    @staticmethod
    def _raw_block_ids(page: PageState) -> set[str]:
        return {source for block in page.blocks for source in block.source_ids}

    def _extract_page(self, page: fitz.Page, page_number: int) -> PageState:
        raw_text = page.get_text()
        nonspace = len(_nonspace(raw_text))
        replacement_ratio = raw_text.count("\ufffd") / max(len(raw_text), 1)
        use_ocr = nonspace < self.config.min_embedded_nonspace_chars or replacement_ratio > self.config.max_replacement_ratio
        text_page = None
        used_ocr = False
        ocr_error = None
        if use_ocr and self.config.enable_ocr_fallback:
            try:
                text_page = page.get_textpage_ocr(dpi=self.config.ocr_dpi, full=True)
                used_ocr = True
            except Exception as exc:  # optional system Tesseract is not guaranteed
                ocr_error = f"{type(exc).__name__}: {exc}"

        payload = page.get_text("dict", sort=False, textpage=text_page) if text_page is not None else page.get_text("dict", sort=False)
        blocks: list[PDFBlock] = []
        figures: list[tuple[float, float, float, float]] = []
        for block_index, raw_block in enumerate(payload.get("blocks", [])):
            block_type = int(raw_block.get("type", 0))
            bbox = tuple(map(float, raw_block.get("bbox", (0, 0, 0, 0))))
            if block_type == 1:
                figures.append(bbox)
                continue
            for line_index, line in enumerate(raw_block.get("lines", [])):
                spans = line.get("spans", [])
                raw_line = "".join(str(span.get("text", "")) for span in spans)
                text = _clean_space(raw_line)
                if not text:
                    continue
                line_bbox = tuple(map(float, line.get("bbox", bbox)))
                sizes = [float(span.get("size", 0.0)) for span in spans if span.get("text")]
                flags = [int(span.get("flags", 0)) for span in spans]
                block_id = f"p{page_number:04d}:b{block_index:04d}:l{line_index:04d}"
                blocks.append(PDFBlock(
                    block_id=block_id,
                    page=page_number,
                    bbox=line_bbox,
                    text=text.translate(LIGATURE_MAP) if self.config.normalize_ligatures else text,
                    raw_text=raw_line,
                    font_size=max(sizes, default=0.0),
                    bold=any(flag & 16 for flag in flags),
                    is_ocr=used_ocr,
                ))

        self._classify_layout(blocks)
        return PageState(
            page=page_number,
            width=float(page.rect.width),
            height=float(page.rect.height),
            blocks=blocks,
            tables=[],
            figures=figures,
            used_ocr=used_ocr,
            ocr_error=ocr_error,
            raw_text_sha256=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
            raw_block_count=len(blocks),
        )

    @staticmethod
    def _classify_layout(blocks: list[PDFBlock]) -> None:
        body_sizes = [block.font_size for block in blocks if block.font_size > 0 and len(block.text) > 20]
        normal = median(body_sizes) if body_sizes else median([block.font_size for block in blocks if block.font_size > 0] or [10.0])
        for block in blocks:
            stripped = block.text.strip()
            if CAPTION_RE.match(stripped):
                block.layout_type = "caption"
            elif HEADING_RE.match(stripped) or (
                len(stripped) <= 120 and block.font_size >= normal * 1.22 and not stripped.endswith((".", "。", ";", "；"))
            ):
                block.layout_type = "title"

    @staticmethod
    def _table_markdown(rows: Sequence[Sequence[Any]]) -> str:
        cleaned = [[_clean_space("" if cell is None else str(cell)).replace("|", "\\|") for cell in row] for row in rows]
        cleaned = [row for row in cleaned if any(row)]
        if not cleaned:
            return ""
        width = max(len(row) for row in cleaned)
        cleaned = [row + [""] * (width - len(row)) for row in cleaned]
        header = cleaned[0]
        body = cleaned[1:]
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
        lines.extend("| " + " | ".join(row) + " |" for row in body)
        return "\n".join(lines)

    def _extract_tables_inline(self, page: fitz.Page, page_number: int) -> list[TableRegion]:
        try:
            finder = page.find_tables()
        except Exception:
            return []
        output: list[TableRegion] = []
        for index, table in enumerate(getattr(finder, "tables", []) or []):
            try:
                markdown = self._table_markdown(table.extract())
            except Exception:
                continue
            if not markdown:
                continue
            output.append(TableRegion(
                page=page_number,
                bbox=tuple(map(float, table.bbox)),
                markdown=markdown,
                table_id=f"p{page_number:04d}:table:{index:03d}",
            ))
        return output

    def _extract_tables_document(
        self,
        doc: fitz.Document,
        pages: list[PageState],
    ) -> None:
        """Extract tables with a recoverable per-page timeout.

        RAGFlow treats page-local DLA / table-structure failures as recoverable.
        PyMuPDF's table finder cannot be interrupted in-process, so a worker is
        restarted after an abnormal page. Text blocks and coordinates remain
        intact on that page and the failure is exposed in diagnostics.
        """
        source = Path(str(getattr(doc, "name", "")))
        if not source.is_file():
            for page_number, page in enumerate(doc, 1):
                pages[page_number - 1].tables = self._extract_tables_inline(
                    page,
                    page_number,
                )
            return

        timeout = max(float(self.config.table_page_timeout_seconds), 0.01)
        context = multiprocessing.get_context("spawn")
        cursor = 0
        while cursor < len(pages):
            parent_connection, child_connection = context.Pipe(duplex=False)
            process = context.Process(
                target=_table_document_worker,
                args=(str(source), cursor, len(pages), child_connection),
                daemon=True,
            )
            process.start()
            child_connection.close()
            restart_at: Optional[int] = None
            try:
                for page_index in range(cursor, len(pages)):
                    if not parent_connection.poll(timeout):
                        pages[page_index].table_error = (
                            f"TimeoutError: table detection exceeded {timeout:g}s"
                        )
                        restart_at = page_index + 1
                        break
                    try:
                        message = parent_connection.recv()
                    except EOFError:
                        pages[page_index].table_error = (
                            "WorkerError: table detection worker exited early"
                        )
                        restart_at = page_index + 1
                        break
                    if int(message.get("page", -1)) != page_index + 1:
                        pages[page_index].table_error = (
                            "WorkerError: table detection returned an unexpected page"
                        )
                        restart_at = page_index + 1
                        break
                    if message.get("error"):
                        pages[page_index].table_error = str(message["error"])
                    tables = []
                    for table_index, table in enumerate(message.get("tables") or []):
                        markdown = self._table_markdown(table.get("rows") or [])
                        if not markdown:
                            continue
                        tables.append(TableRegion(
                            page=page_index + 1,
                            bbox=tuple(map(float, table["bbox"])),
                            markdown=markdown,
                            table_id=(
                                f"p{page_index + 1:04d}:table:{table_index:03d}"
                            ),
                        ))
                    pages[page_index].tables = tables
            finally:
                parent_connection.close()
                process.join(timeout=0.5)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2.0)
            if restart_at is None:
                break
            cursor = restart_at

    def _assign_columns_document(self, pages: list[PageState]) -> None:
        detections = [self._detect_page_columns(page) for page in pages]
        counts = Counter(len(centers) if centers else 1 for centers in detections)
        first_counts = [len(centers) if centers else 1 for centers in detections]
        mode_count = max(counts, key=lambda key: (counts[key], -first_counts.index(key))) if counts else 1
        if mode_count == 1:
            for page in pages:
                for block in page.blocks:
                    block.column_id = 0
            return
        for page, centers in zip(pages, detections):
            if len(centers) < 2:
                centers = self._kmeans_x(page.blocks, mode_count, page.width)
            for block in page.blocks:
                if block.width >= page.width * 0.72:
                    block.column_id = -1
                else:
                    block.column_id = min(range(len(centers)), key=lambda i: abs(block.x0 - centers[i])) if centers else 0

    def _detect_page_columns(self, page: PageState) -> list[float]:
        lines = [block for block in page.blocks if block.kind == "text" and block.width < page.width * 0.80]
        if len(lines) < 6 or page.width <= 0:
            return []
        bins = 160
        coverage = [0] * bins
        for block in lines:
            start = max(0, min(bins - 1, int(block.x0 / page.width * bins)))
            end = max(start, min(bins - 1, int(block.x1 / page.width * bins)))
            for index in range(start, end + 1):
                coverage[index] += 1
        low = max(1, math.floor(len(lines) * 0.15))
        gaps: list[tuple[int, int]] = []
        index = int(bins * 0.10)
        limit = int(bins * 0.90)
        while index < limit:
            if coverage[index] <= low:
                end = index
                while end < limit and coverage[end] <= low:
                    end += 1
                if end - index >= max(3, int(bins * 0.04)):
                    gaps.append((index, end))
                index = end
            else:
                index += 1
        if gaps:
            start, end = max(gaps, key=lambda pair: pair[1] - pair[0])
            split = (start + end) / 2 / bins * page.width
            left = [block for block in lines if (block.x0 + block.x1) / 2 < split]
            right = [block for block in lines if (block.x0 + block.x1) / 2 >= split]
            minimum = max(2, math.ceil(len(lines) * 0.12))
            if len(left) >= minimum and len(right) >= minimum:
                return [median([block.x0 for block in left]), median([block.x0 for block in right])]
        centers = self._kmeans_x(lines, 2, page.width)
        if len(centers) == 2:
            groups = [[block for block in lines if min(range(2), key=lambda i: abs(block.x0 - centers[i])) == group] for group in range(2)]
            if min(map(len, groups)) >= math.ceil(len(lines) * 0.30) and centers[1] - centers[0] >= page.width * 0.10:
                return centers
        return []

    @staticmethod
    def _kmeans_x(blocks: Sequence[PDFBlock], count: int, page_width: float) -> list[float]:
        values = sorted(block.x0 for block in blocks if block.width < page_width * 0.85)
        if len(values) < count or count < 2:
            return []
        centers = [values[round(i * (len(values) - 1) / (count - 1))] for i in range(count)]
        for _ in range(20):
            groups = [[] for _ in centers]
            for value in values:
                groups[min(range(len(centers)), key=lambda i: abs(value - centers[i]))].append(value)
            updated = [sum(group) / len(group) if group else centers[i] for i, group in enumerate(groups)]
            if max(abs(a - b) for a, b in zip(updated, centers)) < 0.1:
                break
            centers = updated
        return sorted(centers)

    @staticmethod
    def _receipt(receipts: list[dict[str, Any]], block: PDFBlock, reason: str, replacement: Optional[str] = None) -> None:
        receipts.append({
            "block_id": block.block_id, "page": block.page,
            "bbox": [round(value, 3) for value in block.bbox],
            "reason": reason, "text": block.text,
            "replacement": replacement,
        })

    def _deduplicate(self, blocks: list[PDFBlock], receipts: list[dict[str, Any]]) -> list[PDFBlock]:
        kept: list[PDFBlock] = []
        for block in sorted(blocks, key=lambda row: (row.page, row.y0, row.x0, row.block_id)):
            normalized = _nonspace(block.text).casefold()
            duplicate = None
            for prior in kept:
                if prior.page != block.page or prior.column_id != block.column_id:
                    continue
                prior_normalized = _nonspace(prior.text).casefold()
                contained = _intersection_ratio(block.bbox, prior.bbox) >= 0.85
                reverse_contained = _intersection_ratio(prior.bbox, block.bbox) >= 0.85
                if normalized == prior_normalized and (contained or reverse_contained):
                    duplicate = prior
                    break
                if block.is_ocr and prior.is_ocr and contained and normalized and normalized in prior_normalized:
                    duplicate = prior
                    break
            if duplicate is None:
                kept.append(block)
            else:
                self._receipt(receipts, block, "duplicate_overlap", duplicate.block_id)
        return kept

    def _filter_watermarks(self, blocks: list[PDFBlock], receipts: list[dict[str, Any]]) -> list[PDFBlock]:
        candidates = [block for block in blocks if re.fullmatch(r"[A-Za-z0-9]", block.text)]
        counts = Counter(block.text for block in candidates)
        promoted = set()
        for text, count in counts.items():
            rows = [block for block in candidates if block.text == text]
            if count >= self.config.watermark_min_occurrences and len({round(row.x0 / 10) for row in rows}) >= 3 and len({round(row.y0 / 10) for row in rows}) >= 3:
                promoted.add(text)
        output = []
        for block in blocks:
            if block.text in promoted and re.fullmatch(r"[A-Za-z0-9]", block.text):
                self._receipt(receipts, block, "watermark_glyph")
            else:
                output.append(block)
        return output

    def _remove_header_footer(self, pages: list[PageState], receipts: list[dict[str, Any]]) -> None:
        occurrences: dict[tuple[str, str], set[int]] = defaultdict(set)
        for page in pages:
            for block in page.blocks:
                region = "top" if block.y1 <= page.height * self.config.header_footer_band_fraction else "bottom" if block.y0 >= page.height * (1 - self.config.header_footer_band_fraction) else None
                key = _normal_running_text(block.text)
                if region and 1 < len(key) <= 180:
                    occurrences[(region, key)].add(page.page)
        threshold = max(2, math.ceil(len(pages) * self.config.header_footer_min_page_fraction))
        repeated = {key for key, page_ids in occurrences.items() if len(page_ids) >= threshold}
        for page in pages:
            kept = []
            for block in page.blocks:
                region = "top" if block.y1 <= page.height * self.config.header_footer_band_fraction else "bottom" if block.y0 >= page.height * (1 - self.config.header_footer_band_fraction) else None
                if region and (region, _normal_running_text(block.text)) in repeated:
                    self._receipt(receipts, block, f"header_footer_{region}")
                else:
                    kept.append(block)
            page.blocks = kept

    def _remove_toc_pages(self, doc: fitz.Document, pages: list[PageState], receipts: list[dict[str, Any]]) -> None:
        front_limit = min(len(pages), max(3, math.ceil(len(pages) * 0.20)))
        for page in pages[:front_limit]:
            text = "\n".join(block.text for block in page.blocks)
            if TOC_HEADING_RE.search(text) and len(TOC_ENTRY_RE.findall(text)) >= 3:
                for block in page.blocks:
                    self._receipt(receipts, block, "toc_page")
                page.blocks = []

    @staticmethod
    def _reading_order(page: PageState) -> list[PDFBlock]:
        blocks = list(page.blocks)
        if not blocks:
            return []
        anchors = sorted([block for block in blocks if block.column_id == -1], key=lambda row: (row.y0, row.x0))
        remaining = [block for block in blocks if block.column_id != -1]
        output: list[PDFBlock] = []
        lower = -math.inf
        for anchor in anchors:
            band = [block for block in remaining if lower <= (block.y0 + block.y1) / 2 < anchor.y0]
            output.extend(sorted(band, key=lambda row: (row.column_id, row.y0, row.x0)))
            used = {block.block_id for block in band}
            remaining = [block for block in remaining if block.block_id not in used]
            output.append(anchor)
            lower = anchor.y1
        output.extend(sorted(remaining, key=lambda row: (row.column_id, row.y0, row.x0)))
        return output

    def _dehyphenate(self, blocks: list[PDFBlock], receipts: list[dict[str, Any]]) -> list[PDFBlock]:
        output: list[PDFBlock] = []
        index = 0
        while index < len(blocks):
            block = blocks[index]
            block.text = re.sub(r"[\ufffd\u00ad]\s?", "", block.text)
            if index + 1 < len(blocks):
                following = blocks[index + 1]
                trailing = block.text.rstrip()
                leading = following.text.lstrip()
                adjacent = following.page == block.page and following.column_id == block.column_id and following.y0 > block.y0 and following.y0 - block.y1 <= max(block.height, following.height, 1.0) * 2.5
                if trailing and leading and trailing[-1] in BROKEN_HYPHENS and trailing[-2:-1].isalpha() and leading[:1].islower() and adjacent:
                    replacement = trailing[:-1] + leading
                    merged = self._merge_pair(block, following, replacement, layout_type=block.layout_type)
                    self._receipt(receipts, block, "dehyphenated", merged.text)
                    output.append(merged)
                    index += 2
                    continue
            output.append(block)
            index += 1
        return output

    @staticmethod
    def _merge_pair(left: PDFBlock, right: PDFBlock, text: str, *, layout_type: str = "text") -> PDFBlock:
        return PDFBlock(
            block_id=left.block_id,
            page=left.page,
            page_end=max(left.page_end or left.page, right.page_end or right.page),
            bbox=_rect_union([left.bbox, right.bbox]),
            text=text,
            raw_text=left.raw_text + "\n" + right.raw_text,
            kind=left.kind,
            layout_type=layout_type,
            column_id=left.column_id,
            font_size=max(left.font_size, right.font_size),
            bold=left.bold or right.bold,
            is_ocr=left.is_ocr or right.is_ocr,
            source_ids=list(dict.fromkeys(left.source_ids + right.source_ids)),
        )

    def _vertical_merge(self, blocks: list[PDFBlock]) -> list[PDFBlock]:
        output: list[PDFBlock] = []
        for block in blocks:
            if not output:
                output.append(block)
                continue
            previous = output[-1]
            same_flow = previous.page == block.page and previous.column_id == block.column_id and previous.layout_type == block.layout_type == "text"
            gap = block.y0 - previous.y1
            line_height = max(previous.height, block.height, previous.font_size, block.font_size, 1.0)
            aligned = abs(previous.x0 - block.x0) <= max(24.0, line_height * 2.0)
            if same_flow and -line_height * 0.5 <= gap <= line_height * 1.35 and aligned:
                separator = "" if re.search(r"[\u3400-\u9fff]$", previous.text) and re.match(r"^[\u3400-\u9fff]", block.text) else " "
                output[-1] = self._merge_pair(previous, block, previous.text.rstrip() + separator + block.text.lstrip())
            else:
                output.append(block)
        return output

    def _replace_tables_and_figures(self, page: PageState, blocks: list[PDFBlock], receipts: list[dict[str, Any]]) -> list[PDFBlock]:
        output = list(blocks)
        for table in page.tables:
            kept = []
            sources = []
            for block in output:
                if block.page == page.page and _intersection_ratio(block.bbox, table.bbox) >= 0.55:
                    sources.extend(block.source_ids)
                    self._receipt(receipts, block, "table_text_replaced", table.table_id)
                else:
                    kept.append(block)
            kept.append(PDFBlock(
                block_id=table.table_id, page=page.page, bbox=table.bbox,
                text=table.markdown, raw_text=table.markdown,
                kind="table", layout_type="table", column_id=-1,
                source_ids=list(dict.fromkeys(sources)) or [table.table_id],
            ))
            output = kept
        for index, bbox in enumerate(page.figures):
            output.append(PDFBlock(
                block_id=f"p{page.page:04d}:figure:{index:03d}", page=page.page,
                bbox=bbox, text="", raw_text="", kind="figure",
                layout_type="figure", column_id=-1,
            ))
        return sorted(output, key=lambda row: (row.page, row.y0, 0 if row.column_id == -1 else 1, row.column_id, row.x0))

    @staticmethod
    def _render_text(blocks: list[PDFBlock]) -> str:
        by_page: dict[int, list[PDFBlock]] = defaultdict(list)
        for block in blocks:
            if block.text.strip():
                by_page[block.page].append(block)
        rendered = []
        for page in sorted(by_page):
            body = "\n\n".join(block.text.strip() for block in by_page[page] if block.text.strip())
            if body:
                rendered.append(f"[Page {page}]\n{body}")
        return "\n\n".join(rendered)
