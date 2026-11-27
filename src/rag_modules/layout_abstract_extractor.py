"""Deterministic, layout-aware extraction of a paper's front-matter abstract.

This module has one responsibility: identify an abstract from PDF text blocks while
preserving its source page.  It does not chunk paragraphs, build indices, infer
keywords, classify queries, or call an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, Optional

import fitz


@dataclass(frozen=True)
class LayoutAbstractExtraction:
    """A deterministic abstract candidate selected from PDF layout blocks."""

    text: str
    source: str
    page_start: int
    page_end: int
    is_truncated: bool
    method: str = "layout_blocks_v1"


@dataclass(frozen=True)
class _TextBlock:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    page_width: float
    page_height: float
    text: str

    @property
    def width(self) -> float:
        return self.x1 - self.x0


class LayoutAwareAbstractExtractor:
    """Extract explicit or unlabeled front-matter abstracts from PDF blocks."""

    MAX_ABSTRACT_CHARS = 2000
    MIN_PROSE_CHARS = 120
    METHOD = "layout_blocks_v1"

    _END_HEADING_RE = re.compile(r"^(?:keywords?|key\s+words|introduction)\b", re.I)
    _STRUCTURED_HEADING_RE = re.compile(
        r"^(background|objective|objectives|purpose|methods?|results?|findings|"
        r"limitations?|conclusions?)\s*:?[\s]*$",
        re.I,
    )
    _STRUCTURED_PREFIX_RE = re.compile(
        r"^(background|objective|objectives|purpose|methods?|results?|findings|"
        r"limitations?|conclusions?)\s*:",
        re.I,
    )
    _AFFILIATION_TERM_RE = re.compile(
        r"\b(?:department|university|institute|hospital|medical school|school of|"
        r"research program|research programme|research center|research centre|"
        r"faculty of|laboratory of|clinic|ministry of education)\b",
        re.I,
    )
    _PUBLISHER_PREFIX_RE = re.compile(
        r"^(?:open access|edited by|reviewed by|correspondence|received|accepted|"
        r"published|citation|copyright|conflict of interest|reference information|"
        r"specialty section|type\s|doi\s|license\s|additional declarations|"
        r"version of record|read full license)",
        re.I,
    )
    _COVER_MARKER_RE = re.compile(
        r"\b(?:license|additional declarations|version of record|posted date|"
        r"research article|read full license)\b",
        re.I,
    )
    _BODY_HEADING_RE = re.compile(
        r"^(?:\d+\.?\s*)?(?:introduction|materials and methods|methods|results|"
        r"discussion|conclusions?)\b",
        re.I,
    )

    def extract(self, pdf_path: Path) -> Optional[LayoutAbstractExtraction]:
        """Return a high-confidence layout candidate, otherwise ``None``."""
        path = Path(pdf_path)
        if not path.is_file() or path.suffix.lower() != ".pdf":
            return None

        with fitz.open(str(path)) as document:
            if not document:
                return None
            scan_pages = min(2, len(document))
            first_two = self._read_blocks(document, scan_pages)
            blocks = list(first_two)
            if len(document) >= 3 and self._allows_delayed_front_matter(first_two):
                blocks.extend(self._read_blocks(document, 3, start_page=2))

        explicit = self._extract_explicit(blocks)
        if explicit is not None:
            return explicit
        return self._extract_unlabeled(blocks, max_page=2)

    def _read_blocks(
        self, document: fitz.Document, stop_page: int, start_page: int = 0
    ) -> list[_TextBlock]:
        blocks: list[_TextBlock] = []
        for page_index in range(start_page, min(stop_page, len(document))):
            page = document[page_index]
            for raw in page.get_text("blocks", sort=False):
                if len(raw) < 7 or int(raw[6]) != 0:
                    continue
                text = self._normalize_text(str(raw[4]))
                if not text:
                    continue
                blocks.append(
                    _TextBlock(
                        page=page_index + 1,
                        x0=float(raw[0]),
                        y0=float(raw[1]),
                        x1=float(raw[2]),
                        y1=float(raw[3]),
                        page_width=float(page.rect.width),
                        page_height=float(page.rect.height),
                        text=text,
                    )
                )
        return sorted(blocks, key=lambda item: (item.page, item.y0, item.x0))

    def _allows_delayed_front_matter(self, blocks: Iterable[_TextBlock]) -> bool:
        text = " ".join(block.text for block in blocks)
        if not self._COVER_MARKER_RE.search(text):
            return False
        return not any(
            self._BODY_HEADING_RE.match(self._first_line(block.text))
            for block in blocks
        )

    def _extract_explicit(
        self, blocks: list[_TextBlock]
    ) -> Optional[LayoutAbstractExtraction]:
        for position, block in enumerate(blocks):
            inline = self._explicit_abstract_remainder(block.text)
            if inline is None:
                continue
            parts: list[str] = [inline] if inline else []
            pages: list[int] = [block.page] if inline else []
            structured_seen: set[str] = set()

            for candidate in blocks[position + 1 :]:
                if candidate.page > block.page + 1:
                    break
                if not self._is_explicit_content_region(candidate, block):
                    continue
                first_line = self._first_line(candidate.text)
                if self._END_HEADING_RE.match(first_line):
                    break
                structured = self._structured_label(first_line)
                if (
                    structured == "background"
                    and structured in structured_seen
                    and len(" ".join(parts)) >= self.MIN_PROSE_CHARS
                ):
                    break
                if structured:
                    structured_seen.add(structured)
                if self._is_publisher_or_affiliation(candidate.text):
                    continue
                if structured or self._looks_like_explicit_content(candidate.text):
                    parts.append(candidate.text)
                    pages.append(candidate.page)

            return self._finalize(parts, "explicit_heading", pages)
        return None

    def _extract_unlabeled(
        self, blocks: list[_TextBlock], max_page: int
    ) -> Optional[LayoutAbstractExtraction]:
        for page_number in range(1, max_page + 1):
            page_blocks = [block for block in blocks if block.page == page_number]
            parts: list[str] = []
            pages: list[int] = []
            started = False
            for block in page_blocks:
                first_line = self._first_line(block.text)
                if (
                    self._END_HEADING_RE.match(first_line)
                    and self._is_semantic_boundary_region(block)
                ):
                    if started:
                        break
                    continue
                if not self._is_content_region(block):
                    continue
                if self._is_publisher_or_affiliation(block.text):
                    continue
                structured = self._structured_label(first_line)
                if not started:
                    if not (structured or self._looks_like_prose(block.text)):
                        continue
                    started = True
                    parts.append(block.text)
                    pages.append(block.page)
                    continue
                # 无标题摘要在 Nature/JCI/Frontiers 版式中通常是一个完整
                # 文本块；后续普通 prose 很可能已经是无标题正文。只有明确
                # 的结构化摘要小标题才允许继续扩展。
                if structured:
                    parts.append(block.text)
                    pages.append(block.page)
                    continue
                break

            extraction = self._finalize(parts, "front_matter_fallback", pages)
            if extraction is not None:
                return extraction
        return None

    def _is_content_region(self, block: _TextBlock) -> bool:
        if block.y0 < block.page_height * 0.035:
            return False
        if block.y0 > block.page_height * 0.94:
            return False
        width_ratio = block.width / max(block.page_width, 1.0)
        x_ratio = block.x0 / max(block.page_width, 1.0)
        return width_ratio >= 0.35 and (x_ratio >= 0.20 or width_ratio >= 0.65)

    def _is_explicit_content_region(
        self, block: _TextBlock, heading: _TextBlock
    ) -> bool:
        """Keep short wrapped lines once an explicit Abstract anchor is known."""
        if block.y0 < block.page_height * 0.035:
            return False
        if block.y0 > block.page_height * 0.94:
            return False
        same_column = abs(block.x0 - heading.x0) <= block.page_width * 0.14
        return same_column or self._is_content_region(block)

    def _is_semantic_boundary_region(self, block: _TextBlock) -> bool:
        """Allow short main-column headings to terminate an unlabeled abstract."""
        if block.y0 < block.page_height * 0.035:
            return False
        if block.y0 > block.page_height * 0.94:
            return False
        x_ratio = block.x0 / max(block.page_width, 1.0)
        width_ratio = block.width / max(block.page_width, 1.0)
        return x_ratio >= 0.12 or width_ratio >= 0.35

    def _looks_like_prose(self, text: str) -> bool:
        compact = " ".join(text.split())
        words = compact.split()
        if len(compact) < self.MIN_PROSE_CHARS or len(words) < 20:
            return False
        if self._PUBLISHER_PREFIX_RE.match(compact):
            return False
        if not re.search(r"[.!?。！？]", compact):
            return False
        alpha_count = sum(character.isalpha() for character in compact)
        return alpha_count / max(len(compact), 1) >= 0.58

    def _looks_like_explicit_content(self, text: str) -> bool:
        """Accept wrapped lines after an explicit heading without re-detecting prose."""
        compact = " ".join(text.split())
        if len(compact) < 20 or len(compact.split()) < 3:
            return False
        if self._PUBLISHER_PREFIX_RE.match(compact):
            return False
        alpha_count = sum(character.isalpha() for character in compact)
        return alpha_count / max(len(compact), 1) >= 0.50

    def _is_publisher_or_affiliation(self, text: str) -> bool:
        compact = " ".join(text.split())
        if self._PUBLISHER_PREFIX_RE.match(compact):
            return True
        if self._looks_like_author_list(compact):
            return True
        prefix = compact[:360]
        affiliation_terms = self._AFFILIATION_TERM_RE.findall(prefix)
        if len(affiliation_terms) >= 2:
            return True
        if affiliation_terms and len(compact.split()) < 45:
            return True
        return False

    def _looks_like_author_list(self, text: str) -> bool:
        """Reject long name lists without relying on publisher-specific templates."""
        compact = " ".join(text.split())
        if len(compact) > 800 or compact.count(",") < 3:
            return False
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]*", compact)
        if len(words) < 8:
            return False
        capitalized = sum(1 for word in words if word[0].isupper())
        return capitalized / len(words) >= 0.48

    def _explicit_abstract_remainder(self, text: str) -> Optional[str]:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return None
        first = lines[0]
        if re.fullmatch(r"abstract", first, re.I):
            return " ".join(lines[1:]).strip()
        match = re.match(r"^abstract\s*[:：\-—]\s*(.+)$", first, re.I)
        if match:
            return " ".join([match.group(1), *lines[1:]]).strip()
        if re.match(r"^abstract\s+", first, re.I) and len(first) >= 80:
            return re.sub(r"^abstract\s+", "", " ".join(lines), flags=re.I).strip()
        return None

    def _structured_label(self, first_line: str) -> Optional[str]:
        exact = self._STRUCTURED_HEADING_RE.match(first_line)
        if exact:
            return exact.group(1).lower()
        prefix = self._STRUCTURED_PREFIX_RE.match(first_line)
        return prefix.group(1).lower() if prefix else None

    def _finalize(
        self, parts: list[str], source: str, pages: list[int]
    ) -> Optional[LayoutAbstractExtraction]:
        text = "\n".join(part.strip() for part in parts if part.strip()).strip()
        if len(text) < self.MIN_PROSE_CHARS or not pages:
            return None
        is_truncated = len(text) > self.MAX_ABSTRACT_CHARS
        return LayoutAbstractExtraction(
            text=text[: self.MAX_ABSTRACT_CHARS],
            source=source,
            page_start=min(pages),
            page_end=max(pages),
            is_truncated=is_truncated,
        )

    @staticmethod
    def _first_line(text: str) -> str:
        return next((line.strip() for line in text.splitlines() if line.strip()), "")

    @staticmethod
    def _normalize_text(text: str) -> str:
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
        return "\n".join(lines).strip()
