"""RAGFlow paper-template compatible structured chunking.

This module ports the bounded parts of the pinned RAGFlow v1.0.0-rc2 paper
pipeline that sit between parsed PDF records and embedding:

* TitleChunker(method=group,hierarchy=0)
* 32/1024-token adjacent-text grouping inside the selected title level
* atomic table/image records
* sentence-first then token-hard splitting at 512 CL100K tokens
* merged page/bbox/source-block provenance

RAGFlow resolves the embedding model from the knowledge base rather than from
the paper template.  PB5R4 therefore selects local BAAI/bge-m3 separately; it
is compatible with this output but is not represented here as an upstream
hard-coded default.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Iterable, Optional

import tiktoken


BODY_LEVEL = 1000
MIN_GROUP_TOKENS = 32
MAX_GROUP_TOKENS = 1024
CHUNK_TOKEN_CAP = 512
DEFAULT_TIKTOKEN_CACHE = Path(__file__).resolve().parents[2] / "models" / "tiktoken-cache"


# These are the level families shipped by the pinned paper template.  The
# original Go path compiles the expressions as prefix matches, so Python does
# the same with re.match rather than re.fullmatch.
TITLE_LEVEL_FAMILIES: tuple[tuple[str, ...], ...] = (
    (r"^#[^#]", r"^##[^#]", r"^###[^#]", r"^####[^#]"),
    (
        r"第[零一二三四五六七八九十百0-9]+(分?编|部分)",
        r"第[零一二三四五六七八九十百0-9]+章",
        r"第[零一二三四五六七八九十百0-9]+节",
        r"第[零一二三四五六七八九十百0-9]+条",
        r"[\(（][零一二三四五六七八九十百]+[\)）]",
    ),
    (
        r"第[0-9]+章",
        r"第[0-9]+节",
        r"[0-9]{1,2}[\. 、]",
        r"[0-9]{1,2}\.[0-9]{1,2}($|[^a-zA-Z/%~.-])",
        r"[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,2}",
    ),
    (
        r"第[零一二三四五六七八九十百0-9]+章",
        r"第[零一二三四五六七八九十百0-9]+节",
        r"[零一二三四五六七八九十百]+[ 、]",
        r"[\(（][零一二三四五六七八九十百]+[\)）]",
        r"[\(（][0-9]{0,2}[\)）]",
    ),
    (
        r"PART (ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)",
        r"Chapter (I+V?|VI*|XI|IX|X)",
        r"Section [0-9]+",
        r"Article [0-9]+",
    ),
)

_BULLET_FAMILIES: tuple[tuple[str, ...], ...] = (
    TITLE_LEVEL_FAMILIES[1],
    (
        r"第[0-9]+章", r"第[0-9]+节", r"[0-9]{0,2}[\. 、]",
        r"[0-9]{0,2}\.[0-9]{0,2}[^a-zA-Z/%~-]",
        r"[0-9]{0,2}\.[0-9]{0,2}\.[0-9]{0,2}",
        r"[0-9]{0,2}\.[0-9]{0,2}\.[0-9]{0,2}\.[0-9]{0,2}",
    ),
    TITLE_LEVEL_FAMILIES[3],
    TITLE_LEVEL_FAMILIES[4],
)

_NOT_BULLET_PATTERNS = (
    re.compile(r"^0"),
    re.compile(r"^[0-9]+ +[0-9~个只-]"),
    re.compile(r"^[0-9]+\.{2,}"),
    re.compile(r"^[0-9]+(\.[0-9]+){2,}[的中]"),
)
_LAYOUT_HEADING_RE = re.compile(r"(section|title|head)", re.I)
_NOT_TITLE_PUNCT_RE = re.compile(r"[,;，。；！!]")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])(?:\s+|$)")


def _encoder() -> tiktoken.Encoding:
    cache = Path(os.getenv("TIKTOKEN_CACHE_DIR", str(DEFAULT_TIKTOKEN_CACHE)))
    if not cache.exists():
        raise FileNotFoundError(
            "CL100K cache is missing. Prepare the tokenizer cache at "
            f"{cache}"
        )
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache))
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count the same CL100K tokens used by RAGFlow's title chunk cap."""
    return len(_encoder().encode(text, disallowed_special=()))


@dataclass(frozen=True)
class StructuredRecord:
    text: str
    doc_type: str
    layout: str
    ck_type: str
    page_start: int
    page_end: int
    bbox: tuple[float, float, float, float]
    source_block_ids: tuple[str, ...]
    ocr: bool = False
    level: int = BODY_LEVEL
    section_id: int = 0

    @property
    def is_text(self) -> bool:
        return self.doc_type == "text"


@dataclass
class RAGFlowPaperChunk:
    text: str
    doc_type: str
    section_id: int
    section_title: Optional[str]
    page_start: int
    page_end: int
    bboxes: list[list[float]] = field(default_factory=list)
    positions: list[list[float]] = field(default_factory=list)
    source_block_ids: list[str] = field(default_factory=list)
    layout_types: list[str] = field(default_factory=list)
    ocr: bool = False
    token_count: int = 0
    source_record_count: int = 0

    def stable_suffix(self) -> str:
        payload = "|".join(
            [str(self.section_id), self.doc_type, *self.source_block_ids, self.text]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _is_not_bullet(text: str) -> bool:
    return not any(pattern.match(text) for pattern in _NOT_BULLET_PATTERNS)


def _looks_like_body(text: str) -> bool:
    if re.match(r"^第[零一二三四五六七八九十百0-9]+条", text):
        return False
    if len(text.split()) > 12 or (" " not in text and len(text) >= 32):
        return True
    return bool(_NOT_TITLE_PUNCT_RE.search(text))


def _select_level_family(records: Iterable[StructuredRecord]) -> tuple[str, ...]:
    records = list(records)
    best: tuple[str, ...] = ()
    best_hits = 0
    for family in TITLE_LEVEL_FAMILIES:
        hits = 0
        for record in records:
            text = record.text.strip()
            if not text or not _is_not_bullet(text):
                continue
            if any(re.match(pattern, text, re.I) for pattern in family):
                hits += 1
        if hits > best_hits:
            best, best_hits = family, hits
    return best


def _outline_similarity(left: str, right: str) -> float:
    left_chars = list(left)
    right_chars = list(right)
    left_pairs = {"".join(left_chars[index:index + 2]) for index in range(max(0, len(left_chars) - 1))}
    right_limit = min(len(left_chars), max(0, len(right_chars) - 1))
    right_pairs = {"".join(right_chars[index:index + 2]) for index in range(right_limit)}
    denominator = max(len(left_pairs), len(right_pairs))
    return len(left_pairs & right_pairs) / denominator if denominator else 0.0


def _outline_levels(
    records: list[StructuredRecord], outline: list[dict[str, Any]]
) -> Optional[tuple[list[int], int]]:
    usable = [row for row in outline if str(row.get("title") or "").strip()]
    if not records or not usable or len(usable) / len(records) <= 0.03:
        return None
    levels: list[int] = []
    for record in records:
        matched = 0
        if record.is_text:
            for row in usable:
                if _outline_similarity(str(row["title"]), record.text) > 0.8:
                    matched = int(row.get("level") or 0) + 1
                    break
        levels.append(matched or BODY_LEVEL)
    most_level = max(1, max(int(row.get("level") or 0) for row in usable))
    return levels, most_level


def _colon_title(text: str) -> bool:
    if not text.endswith((":", "：")):
        return False
    body = text[:-1]
    last = max((body.rfind(mark) for mark in "。？！!?;；."), default=-1)
    return last >= 0 and len(body[last + 1:].strip()) >= 32


def _bullet_fallback(records: list[StructuredRecord], levels: list[int]) -> list[int]:
    hits: list[int] = []
    for family in _BULLET_FAMILIES:
        count = 0
        for record in records:
            text = record.text.strip()
            if record.is_text and _is_not_bullet(text) and any(re.match(pattern, text, re.I) for pattern in family):
                count += 1
        hits.append(count)
    if not hits or max(hits) == 0:
        return levels
    family = _BULLET_FAMILIES[hits.index(max(hits))]
    result = list(levels)
    for index, record in enumerate(records):
        if result[index] != BODY_LEVEL or not record.is_text:
            continue
        text = record.text.strip()
        matched = next(
            (level for level, pattern in enumerate(family, 1) if re.match(pattern, text, re.I) and _is_not_bullet(text)),
            0,
        )
        if matched:
            result[index] = matched
        elif _LAYOUT_HEADING_RE.search(record.layout) and not _looks_like_body(text):
            result[index] = len(family) + 1
    return result


def _resolve_levels(
    records: list[StructuredRecord], outline: Optional[list[dict[str, Any]]] = None
) -> tuple[list[int], int]:
    outlined = _outline_levels(records, outline or [])
    if outlined is not None:
        return outlined
    family = _select_level_family(records)
    fallback_level = len(family) + 1
    levels: list[int] = []
    for record in records:
        text = record.text.strip()
        if not record.is_text or len(text) <= 1 or text.isdigit():
            levels.append(BODY_LEVEL)
            continue
        matched = 0
        if _is_not_bullet(text):
            for index, pattern in enumerate(family, 1):
                if re.match(pattern, text, re.I):
                    matched = index
                    break
        if matched:
            levels.append(matched)
        elif _colon_title(text):
            levels.append(fallback_level)
        elif record.ck_type == "heading" or (
            _LAYOUT_HEADING_RE.search(record.layout) and not _looks_like_body(text)
        ):
            levels.append(fallback_level)
        else:
            levels.append(BODY_LEVEL)

    if not family or all(level == BODY_LEVEL for level in levels):
        levels = _bullet_fallback(records, levels)
    heading_levels = [level for level in levels if level < BODY_LEVEL]
    if not heading_levels:
        return levels, 0
    counts = Counter(heading_levels)
    # Counter.most_common preserves first occurrence for ties, matching the
    # pinned RAGFlow implementation.
    return levels, counts.most_common(1)[0][0]


def _with_sections(
    records: list[StructuredRecord], outline: Optional[list[dict[str, Any]]] = None
) -> list[StructuredRecord]:
    levels, target_level = _resolve_levels(records, outline)
    section_id = 0
    result: list[StructuredRecord] = []
    for index, (record, level) in enumerate(zip(records, levels)):
        if index > 0 and target_level > 0 and level <= target_level:
            section_id += 1
        result.append(
            StructuredRecord(
                **{
                    **record.__dict__,
                    "level": level,
                    "section_id": section_id,
                }
            )
        )
    return result


def _group_records(records: list[StructuredRecord]) -> list[list[StructuredRecord]]:
    groups: list[list[StructuredRecord]] = []
    current: list[StructuredRecord] = []
    token_count = 0
    last_section_id = -2
    for record in records:
        if not record.is_text:
            if current:
                groups.append(current)
            groups.append([record])
            current = []
            token_count = 0
            last_section_id = -2
            continue
        text = record.text.strip()
        if not text:
            continue
        record_tokens = count_tokens(text)
        should_merge = bool(current) and (
            token_count < MIN_GROUP_TOKENS
            or (token_count < MAX_GROUP_TOKENS and record.section_id == last_section_id)
        )
        if should_merge:
            current.append(record)
            token_count += record_tokens
        else:
            if current:
                groups.append(current)
            current = [record]
            token_count = record_tokens
        last_section_id = record.section_id
    if current:
        groups.append(current)
    return groups


def _hard_split(text: str, cap: int) -> list[str]:
    token_ids = _encoder().encode(text, disallowed_special=())
    return [
        _encoder().decode(token_ids[start:start + cap])
        for start in range(0, len(token_ids), cap)
    ]


def _split_to_cap(text: str, cap: int = CHUNK_TOKEN_CAP) -> list[str]:
    if count_tokens(text) <= cap:
        return [text]
    boundaries = [match.end() for match in _SENTENCE_BOUNDARY_RE.finditer(text)]
    segments: list[str] = []
    cursor = 0
    for end in boundaries:
        if end > cursor:
            segments.append(text[cursor:end])
            cursor = end
    if cursor < len(text):
        segments.append(text[cursor:])
    if not segments:
        return _hard_split(text, cap)

    groups: list[str] = []
    current = ""
    for segment in segments:
        candidate = current + segment
        if current and count_tokens(candidate) > cap:
            groups.append(current)
            current = segment
        else:
            current = candidate
    if current:
        groups.append(current)

    result: list[str] = []
    for group in groups:
        if count_tokens(group) <= cap:
            result.append(group)
        else:
            result.extend(_hard_split(group, cap))
    return result


def _positions(records: Iterable[StructuredRecord]) -> list[list[float]]:
    seen: set[tuple[float, ...]] = set()
    result: list[list[float]] = []
    for record in records:
        x0, y0, x1, y1 = record.bbox
        row = (
            float(record.page_start), float(x0), float(x1), float(y0), float(y1)
        )
        if row not in seen:
            seen.add(row)
            result.append(list(row))
    return sorted(result, key=lambda row: (row[0], row[3], row[1]))


def _records_for_piece(
    records: list[StructuredRecord], full_text: str, piece: str, search_from: int
) -> tuple[list[StructuredRecord], int]:
    start = full_text.find(piece, search_from)
    if start < 0:
        return records, search_from
    end = start + len(piece)
    spans: list[tuple[int, int, StructuredRecord]] = []
    cursor = 0
    for record in records:
        record_end = cursor + len(record.text)
        spans.append((cursor, record_end, record))
        cursor = record_end + 1
    selected = [record for left, right, record in spans if right > start and left < end]
    return selected or records, end


def _chunk_from_records(
    records: list[StructuredRecord], text: str, section_title: Optional[str]
) -> RAGFlowPaperChunk:
    normalized_text = text.strip()
    pages = [record.page_start for record in records] + [record.page_end for record in records]
    source_ids = sorted({value for record in records for value in record.source_block_ids})
    layouts = sorted({record.layout for record in records if record.layout})
    positions = _positions(records)
    doc_type = records[0].doc_type if records and not records[0].is_text else "text"
    return RAGFlowPaperChunk(
        text=normalized_text,
        doc_type=doc_type,
        section_id=records[0].section_id,
        section_title=section_title,
        page_start=min(pages),
        page_end=max(pages),
        bboxes=[row[1:] for row in positions],
        positions=positions,
        source_block_ids=source_ids,
        layout_types=layouts,
        ocr=any(record.ocr for record in records),
        token_count=count_tokens(normalized_text),
        source_record_count=len(records),
    )


class RAGFlowPaperChunker:
    """Chunk structured PB5R1 PDF sections with the RAGFlow paper policy."""

    def __init__(self, token_cap: int = CHUNK_TOKEN_CAP):
        if token_cap != CHUNK_TOKEN_CAP:
            raise ValueError("PB5R4 freezes the RAGFlow paper token cap at 512")
        self.token_cap = token_cap

    def records_from_sections(self, sections: list[dict[str, Any]]) -> list[StructuredRecord]:
        records: list[StructuredRecord] = []
        for row in sections:
            layout = str(row.get("layout_type") or "text").strip().lower()
            doc_type = "table" if layout == "table" else "image" if layout == "figure" else "text"
            text = str(row.get("text") or "")
            if doc_type == "image" and not text.strip():
                text = f"[Figure on page {int(row.get('page_start') or 1)}]"
            if not text.strip():
                continue
            raw_bbox = list(row.get("bbox") or [0.0, 0.0, 0.0, 0.0])
            if len(raw_bbox) != 4:
                raise ValueError(f"invalid PDF bbox: {raw_bbox!r}")
            page_start = int(row.get("page_start") or 1)
            page_end = int(row.get("page_end") or page_start)
            records.append(
                StructuredRecord(
                    text=text.strip(),
                    doc_type=doc_type,
                    layout=layout,
                    ck_type="heading" if _LAYOUT_HEADING_RE.search(layout) else "",
                    page_start=page_start,
                    page_end=page_end,
                    bbox=tuple(float(value) for value in raw_bbox),
                    source_block_ids=tuple(map(str, row.get("source_block_ids") or ())),
                    ocr=bool(row.get("ocr", False)),
                )
            )
        return records

    def chunk_sections(
        self,
        sections: list[dict[str, Any]],
        outline: Optional[list[dict[str, Any]]] = None,
    ) -> list[RAGFlowPaperChunk]:
        records = _with_sections(self.records_from_sections(sections), outline)
        chunks: list[RAGFlowPaperChunk] = []
        active_titles: dict[int, str] = {}
        for record in records:
            if record.level < BODY_LEVEL:
                active_titles[record.section_id] = record.text.strip()
        for group in _group_records(records):
            section_title = next(
                (record.text.strip() for record in reversed(group) if record.level < BODY_LEVEL),
                active_titles.get(group[0].section_id),
            )
            full_text = "\n".join(record.text for record in group) + "\n"
            if not group[0].is_text:
                chunks.append(_chunk_from_records(group, full_text, section_title))
                continue
            cursor = 0
            for piece in _split_to_cap(full_text, self.token_cap):
                selected, cursor = _records_for_piece(group, full_text, piece, cursor)
                chunks.append(_chunk_from_records(selected, piece, section_title))
        return chunks

