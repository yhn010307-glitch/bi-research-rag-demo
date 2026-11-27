"""
BI_Research 数据准备模块
负责学术文献的加载、核心信息提取、分块和向量索引构建

架构决策参考:
- Enhanced Card: BI_Research数据准备模块架构决策_v2.md
- 三元策略: Abstract/Keywords提取
- 多层分块: abstract_keywords / paragraph / section
"""

import hashlib
import logging
import os
import re
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from ..config import DataConfig, ChunkingConfig, DEFAULT_CONFIG
from .canonical_metadata import CanonicalMetadataResolver, doi_from_filename
from .layout_abstract_extractor import (
    LayoutAbstractExtraction,
    LayoutAwareAbstractExtractor,
)
from .pdf_preprocessing import (
    PDFPreprocessingConfig,
    RAGFlowOrderedPDFPreprocessor,
)
from .ragflow_paper_chunking import RAGFlowPaperChunker

logger = logging.getLogger(__name__)

RAGFLOW_CHUNKING_VERSION = "ragflow_paper_group_v1"
METADATA_RULE_VERSION = "m3"


# =============================================================================
# 分块结果数据类
# =============================================================================

@dataclass
class Chunk:
    """分块结果"""
    content: str
    chunk_id: str
    chunk_type: str  # paragraph / section / abstract_keywords
    metadata: dict


# =============================================================================
# 数据准备模块
# =============================================================================

class DataPreparationModule:
    """
    数据准备模块 - 负责学术文献的加载、核心信息提取、分块

    支持功能:
    - PDF文档加载（按类别目录组织）
    - Abstract和Keywords提取（三元策略）
    - 多层分块（段落块、章节块、核心块）
    """

    # 统一的分类配置，供外部复用
    CATEGORY_LABELS = ["brain_heart_axis"]
    YEAR_RANGE = (2020, 2026)

    def __init__(self, config: Optional[DataConfig] = None):
        """
        初始化数据准备模块

        Args:
            config: BI_Research系统配置
        """
        if config is None:
            from ..config import DEFAULT_CONFIG
            config = DEFAULT_CONFIG

        # 如果传入的是BIResearchConfig，提取data配置
        if hasattr(config, 'data') and hasattr(config, 'chunking'):
            self.config = config.data
            self.chunking_config = config.chunking
        else:
            self.config = config
            self.chunking_config = DEFAULT_CONFIG.chunking
        self.documents: List[Document] = []
        self.chunks_dict: Dict[str, List[Chunk]] = {
            'abstract_keywords': [],
            'paragraph': [],
            'section': []
        }

        # 各子模块初始化
        self._pdf_loader: Optional[DirectoryPDFLoader] = None
        self._core_info_extractor: Optional[CoreInfoExtractor] = None
        self._chunker: Optional[DocumentChunker] = None

        logger.info(f"数据准备模块初始化完成，数据目录: {self.config.data_dir}")

    def load_documents(self, category: Optional[str] = None) -> List[Document]:
        """
        加载文档数据

        Args:
            category: 可选，指定类别名称加载

        Returns:
            加载的文档列表
        """
        logger.info(f"正在加载文档，类别: {category or '全部'}...")

        self._pdf_loader = DirectoryPDFLoader(
            self.config.data_dir,
            self.config.categories
        )

        if category:
            self.documents = self._pdf_loader.load_category(category)
        else:
            self.documents = self._pdf_loader.load_all()

        metadata_resolver = CanonicalMetadataResolver(self.config.data_dir)
        for document in self.documents:
            metadata_resolver.enrich(document)

        logger.info(f"成功加载 {len(self.documents)} 个文档")
        return self.documents

    def extract_core_info(self, *, use_llm: bool = False) -> List[Document]:
        """
        提取核心信息（Abstract + Keywords）

        采用三元策略:
        1. Keywords存在 → 直接提取 (source: original)
        2. Keywords缺失但Abstract存在 → 仅在显式 use_llm=True 时用LLM推断
        3. 均缺失 → 降级标记 (source: unavailable)

        Returns:
            添加了核心信息的文档列表
        """
        logger.info("正在提取核心信息（Abstract + Keywords）...")

        if not self.documents:
            raise ValueError("请先调用 load_documents() 加载文档")

        self._core_info_extractor = CoreInfoExtractor(use_llm=use_llm)

        stats = {'with_abstract': 0, 'with_keywords': 0, 'llm_inferred': 0}

        for i, doc in enumerate(self.documents):
            result = self._core_info_extractor.extract(doc)

            if result.has_abstract:
                stats['with_abstract'] += 1
            if result.keywords:
                stats['with_keywords'] += 1
                if result.keywords_source == 'llm_inferred':
                    stats['llm_inferred'] += 1

            if (i + 1) % 10 == 0:
                logger.info(f"处理进度: {i + 1}/{len(self.documents)}")

        logger.info(f"提取完成 - 有Abstract: {stats['with_abstract']}, "
                   f"有Keywords: {stats['with_keywords']}, "
                   f"LLM推断: {stats['llm_inferred']}")

        return self.documents

    def chunk_documents(self) -> Dict[str, List[Chunk]]:
        """
        分块文档

        采用两层分块架构:
        - L1: 段落块（原子单位，100-500字）
        - L2: 章节块（段落聚合，500-2000字）
        - 核心块: Abstract + Keywords（每篇仅1条）

        Returns:
            分块字典 {'abstract_keywords': [...], 'paragraph': [...], 'section': [...]}
        """
        logger.info("正在进行文档分块...")

        if not self.documents:
            raise ValueError("请先调用 load_documents() 和 extract_core_info()")

        self._chunker = DocumentChunker(self.chunking_config)

        all_chunks = {'abstract_keywords': [], 'paragraph': [], 'section': []}

        for i, doc in enumerate(self.documents):
            chunks = self._chunker.chunk(doc)

            for key, chunk_list in chunks.items():
                all_chunks[key].extend(chunk_list)

            if (i + 1) % 10 == 0:
                logger.info(f"处理进度: {i + 1}/{len(self.documents)}")

        self.chunks_dict = all_chunks

        logger.info(f"分块完成 - 核心块: {len(all_chunks['abstract_keywords'])}, "
                   f"段落块: {len(all_chunks['paragraph'])}, "
                   f"章节块: {len(all_chunks['section'])}")

        return self.chunks_dict

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据统计信息

        Returns:
            统计信息字典
        """
        if not self.documents:
            return {}

        categories = {}
        years = {}
        keywords_sources = {'original': 0, 'llm_inferred': 0, 'unavailable': 0}

        for doc in self.documents:
            # 统计类别
            category = doc.metadata.get('category', '未知')
            categories[category] = categories.get(category, 0) + 1

            # 统计年份
            year = doc.metadata.get('year', '未知')
            if year:
                years[year] = years.get(year, 0) + 1

            # 统计Keywords来源
            source = doc.metadata.get('keywords_source', 'unknown')
            if source in keywords_sources:
                keywords_sources[source] += 1

        return {
            'total_documents': len(self.documents),
            'categories': categories,
            'years': years,
            'keywords_sources': keywords_sources,
            'chunks': {
                'abstract_keywords': len(self.chunks_dict['abstract_keywords']),
                'paragraph': len(self.chunks_dict['paragraph']),
                'section': len(self.chunks_dict['section']),
            }
        }

    @classmethod
    def get_supported_categories(cls) -> List[str]:
        """对外提供支持的分类标签列表"""
        return cls.CATEGORY_LABELS

    def export_metadata(self, output_path: str):
        """
        导出元数据到JSON文件

        Args:
            output_path: 输出文件路径
        """
        import json

        metadata_list = []
        for doc in self.documents:
            metadata_list.append({
                'source': doc.metadata.get('source'),
                'filename': doc.metadata.get('filename'),
                'category': doc.metadata.get('category'),
                'year': doc.metadata.get('year'),
                'has_abstract': doc.metadata.get('has_abstract'),
                'keywords_source': doc.metadata.get('keywords_source'),
                'keywords': doc.metadata.get('keywords'),
                'content_length': len(doc.page_content)
            })

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metadata_list, f, ensure_ascii=False, indent=2)

        logger.info(f"元数据已导出到: {output_path}")


# =============================================================================
# PDF加载器
# =============================================================================

class DirectoryPDFLoader:
    """目录批量PDF加载器"""

    def __init__(self, data_dir: Path, categories: List[str]):
        self.data_dir = Path(data_dir)
        self.categories = categories

    def load_all(self) -> List[Document]:
        """加载所有类别的PDF"""
        documents = []

        for category_dir in self.data_dir.iterdir():
            if not category_dir.is_dir():
                continue

            category = category_dir.name
            if category not in self.categories:
                continue

            loader = PDFLoader(category=category)

            for pdf_file in category_dir.glob("*.pdf"):
                try:
                    doc = loader.load(pdf_file)
                    documents.append(doc)
                    logger.debug(f"Loaded: {pdf_file.name} (category: {category})")
                except Exception as e:
                    logger.warning(f"Error loading {pdf_file.name}: {e}")

        return documents

    def load_category(self, category: str) -> List[Document]:
        """加载指定类别的PDF"""
        category_dir = self.data_dir / category
        if not category_dir.exists():
            raise ValueError(f"Category directory not found: {category_dir}")

        loader = PDFLoader(category=category)
        documents = []

        for pdf_file in category_dir.glob("*.pdf"):
            try:
                doc = loader.load(pdf_file)
                documents.append(doc)
                logger.debug(f"Loaded: {pdf_file.name}")
            except Exception as e:
                logger.warning(f"Error loading {pdf_file.name}: {e}")

        return documents


class PDFLoader:
    """PDF document loader backed by the ordered geometry-aware pipeline."""

    def __init__(
        self,
        category: str = "unknown",
        preprocessing_config: Optional[PDFPreprocessingConfig] = None,
    ):
        self.category = category
        self._preprocessor = RAGFlowOrderedPDFPreprocessor(preprocessing_config)

    def load(self, pdf_path: Path) -> Document:
        """加载单个PDF文件"""
        with fitz.open(str(pdf_path)) as doc:
            parsed = self._preprocessor.process(doc)
            full_text = parsed.text
            metadata = self._extract_metadata(doc, pdf_path, full_text)
            metadata["pdf_preprocessing"] = parsed.diagnostics
            metadata["pdf_sections"] = parsed.sections
            metadata["pdf_removal_receipts"] = parsed.receipts
            metadata["pdf_outline"] = [
                {"level": max(0, int(level) - 1), "title": str(title), "page": int(page)}
                for level, title, page, *_ in doc.get_toc(simple=True)
                if str(title).strip()
            ]

        return Document(page_content=full_text, metadata=metadata)

    def _extract_metadata(
        self, doc: fitz.Document, pdf_path: Path, full_text: str
    ) -> dict:
        """提取PDF元数据"""
        pdf_meta = doc.metadata or {}
        filename = pdf_path.stem

        # 提取年份（优先级：PDF元数据 > 文件名）。未知年份保持为空，
        # 不能把运行年份伪装成论文发表年份。
        year = None
        year_source = "unknown"
        current_year = datetime.now().year

        # 1. 尝试从PDF元数据的creationDate提取
        creation_date = pdf_meta.get("creationDate")
        if creation_date:
            year_match = re.search(r'(19|20)\d{2}', str(creation_date))
            if year_match:
                candidate_year = int(year_match.group())
                if 1990 <= candidate_year <= current_year:
                    year = candidate_year
                    year_source = "pdf_creation_date"

        # 2. 如果元数据没有，从文件名提取
        if not year:
            year_match = re.search(r'(19|20)\d{2}', filename)
            if year_match:
                candidate_year = int(year_match.group())
                # 校验年份合理性（文件名的数字不一定是年份）
                if 1990 <= candidate_year <= current_year:
                    year = candidate_year
                    year_source = "filename"
                else:
                    logger.warning("文件名中的年份不合理 (%s)，年份保持未知", candidate_year)

        document_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        paper_id = f"paper_{document_hash[:16]}"
        raw_title = (pdf_meta.get("title") or "").strip()
        title = raw_title or filename
        title_source = "pdf_metadata" if raw_title else "filename"
        raw_author = (pdf_meta.get("author") or "").strip()
        authors = self._parse_authors(raw_author)
        authors_source = "pdf_metadata" if raw_author else "unknown"
        metadata_doi_text = "\n".join(
            value for value in (
                str(pdf_meta.get("subject") or ""),
                str(pdf_meta.get("keywords") or ""),
            ) if value
        )
        doi = doi_from_filename(filename)
        doi_source = "filename_doi" if doi else "unknown"
        if not doi:
            doi = self._extract_doi(metadata_doi_text)
            doi_source = "pdf_metadata" if doi else "unknown"
        if not doi:
            doi = self._extract_doi(full_text[:12000])
            doi_source = "pdf_text" if doi else "unknown"
        keywords = self._parse_keywords(pdf_meta.get("keywords"))
        metadata_sources = {
            "title": title_source,
            "authors": authors_source,
            "year": year_source,
            "doi": doi_source,
            "keywords": "pdf_metadata" if keywords else "unknown",
            "document_hash": "sha256_file_bytes",
        }

        metadata = {
            "source": str(pdf_path),
            "filename": filename,
            "paper_id": paper_id,
            "document_hash": document_hash,
            "metadata_version": "m3",
            "category": self.category,
            "num_pages": len(doc),
            "title": title,
            "title_source": title_source,
            "author": raw_author or None,
            "authors": authors,
            "authors_source": authors_source,
            "keywords": keywords,
            "year": year,
            "year_source": year_source,
            "doi": doi,
            "doi_source": doi_source,
            "metadata_sources": metadata_sources,
        }

        return metadata

    def _parse_authors(self, author_text: str) -> List[str]:
        """把常见 PDF author 字段转换成稳定列表，同时保留原 author 字段。"""
        if not author_text:
            return []
        return [
            author.strip()
            for author in re.split(r"\s*(?:;|\n|\band\b)\s*", author_text, flags=re.I)
            if author.strip()
        ]

    def _extract_doi(self, text: str) -> Optional[str]:
        """从 PDF 元数据和首页文本提取 DOI；找不到时显式返回 None。"""
        match = re.search(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", text, re.I)
        if not match:
            return None
        return match.group(0).rstrip(".,;:)]}").lower()

    def _parse_keywords(self, keywords_str: Optional[str]) -> List[str]:
        """解析关键词字符串"""
        if not keywords_str:
            return []

        keywords = re.split(r'[,;，；]', keywords_str)
        keywords = [k.strip() for k in keywords if k.strip()]

        return keywords


# =============================================================================
# 核心信息提取器
# =============================================================================

@dataclass
class CoreInfoExtractionResult:
    """核心信息提取结果"""
    abstract: Optional[str] = None
    abstract_source: str = "unknown"
    abstract_is_truncated: bool = False
    abstract_extraction_method: str = "unavailable"
    abstract_page_start: Optional[int] = None
    abstract_page_end: Optional[int] = None
    keywords: Optional[List[str]] = None
    keywords_source: str = "unknown"
    has_abstract: bool = True
    extraction_notes: str = ""


class CoreInfoExtractor:
    """核心信息提取器 - 三元策略"""

    # 摘要标题必须独占一行，或通过显式标点与同行正文分隔。
    # 旧规则中的 ``[:\s]*`` 也会匹配正文里的 "summary coupling ..."。
    ABSTRACT_PATTERNS = [
        r'(?i)^\s*abstract\s*$',
        # 英文学术 PDF 常用 "Abstract正文" 的同一文本块导出形式；
        # Abstract 本身是专用标签，因此允许空格分隔的同行正文。
        r'(?i)^\s*abstract\s*(?:[:：\-—]\s*|\s+)(.+)$',
        r'(?i)^\s*摘要\s*$',
        r'(?i)^\s*摘要\s*[:：\-—]\s*(.+)$',
        r'(?i)^\s*summary\s*$',
        # Summary 也是普通词，同行正文必须有显式标点，避免误收方法段。
        r'(?i)^\s*summary\s*[:：\-—]\s*(.+)$',
    ]
    BODY_HEADING_PATTERN = re.compile(
        r'^\s*(?:\d+\.?\s*)?'
        r'(?:introduction|intro|background|results?|methods?|materials\s+and\s+methods)'
        r'\s*$',
        re.I,
    )
    ABSTRACT_END_PATTERN = re.compile(
        r'^\s*(?:\d+\.?\s*)?(?:introduction|keywords?|key\s+words)\b',
        re.I,
    )
    FRONT_MATTER_NON_PROSE_PATTERN = re.compile(
        r'\b(?:department|university|institute|hospital|copyright|license|'
        r'published|accepted|submitted|correspondence|affiliation|citation|'
        r'edited\s+by|reviewed\s+by|doi|https?://|www\.)\b',
        re.I,
    )

    def __init__(self, use_llm: bool = False):
        self._llm = None
        self.use_llm = use_llm
        self._layout_extractor = LayoutAwareAbstractExtractor()

    @property
    def llm(self):
        """延迟加载LLM"""
        if not self.use_llm:
            return None
        if self._llm is None:
            api_key = os.getenv("DASHSCOPE_API_KEY", "")
            if api_key:
                try:
                    from langchain_community.chat_models.tongyi import ChatTongyi
                    self._llm = ChatTongyi(
                        model="qwen-turbo",
                        temperature=0.3
                    )
                except ImportError:
                    logger.warning("未安装tongyi库，LLM推断功能不可用")
        return self._llm

    def extract(self, document: Document) -> CoreInfoExtractionResult:
        """
        提取核心信息（三元策略）

        Returns:
            提取结果
        """
        result = CoreInfoExtractionResult()

        # 1. 已有前两页显式摘要保持原逻辑，缩小版面实验的影响面。
        # layout block 提取器只接管原本需要 fallback/unknown 的 PDF，
        # 不改变 paragraph/section 使用的原始 page_content。
        abstract = self._extract_abstract(document.page_content)
        abstract_source = "explicit_heading" if abstract else "unknown"
        abstract_is_truncated = False
        abstract_extraction_method = "linear_text_v1" if abstract else "unavailable"
        abstract_page_start = None
        abstract_page_end = None

        if not abstract:
            layout_result = self._extract_layout_abstract(document)
            if layout_result is not None:
                abstract = layout_result.text
                abstract_source = layout_result.source
                abstract_is_truncated = layout_result.is_truncated
                abstract_extraction_method = layout_result.method
                abstract_page_start = layout_result.page_start
                abstract_page_end = layout_result.page_end

        # 策略2：Fallback模式 - 无Abstract标签的期刊（Nature/Frontiers/JCI等）
        if not abstract:
            abstract, abstract_is_truncated = self._extract_abstract_fallback_details(
                document.page_content
            )
            if abstract:
                abstract_source = "front_matter_fallback"
                abstract_extraction_method = "linear_text_v1"

        # 2. 三元策略提取Keywords
        doc_keywords = document.metadata.get("keywords", [])

        if doc_keywords and isinstance(doc_keywords, list) and doc_keywords:
            # 策略1: 直接使用PDF元数据中的Keywords
            result.keywords = doc_keywords
            result.keywords_source = "original"
            result.has_abstract = bool(abstract)
            result.abstract = abstract
            result.abstract_source = abstract_source
            result.abstract_is_truncated = abstract_is_truncated
            result.abstract_extraction_method = abstract_extraction_method
            result.abstract_page_start = abstract_page_start
            result.abstract_page_end = abstract_page_end
        elif abstract:
            # 策略2: Abstract存在，尝试LLM推断Keywords
            result.abstract = abstract
            result.abstract_source = abstract_source
            result.abstract_is_truncated = abstract_is_truncated
            result.abstract_extraction_method = abstract_extraction_method
            result.abstract_page_start = abstract_page_start
            result.abstract_page_end = abstract_page_end
            result.has_abstract = True

            if self.llm:
                inferred = self._infer_keywords_with_llm(abstract)
                if inferred:
                    result.keywords = inferred
                    result.keywords_source = "llm_inferred"
                else:
                    result.keywords = self._extract_keywords_from_text(abstract)
                    result.keywords_source = "pattern_matched"
            else:
                result.keywords = self._extract_keywords_from_text(abstract)
                result.keywords_source = "pattern_matched"
        else:
            # 策略3: 均缺失，降级处理
            result.has_abstract = False
            result.keywords_source = "unavailable"
            result.extraction_notes = "Neither keywords nor abstract found"

        # 更新文档元数据
        document.metadata.update({
            "abstract": result.abstract,
            "abstract_source": result.abstract_source,
            "abstract_is_truncated": result.abstract_is_truncated,
            "abstract_extraction_method": result.abstract_extraction_method,
            "abstract_page_start": result.abstract_page_start,
            "abstract_page_end": result.abstract_page_end,
            "keywords": result.keywords,
            "keywords_source": result.keywords_source,
            "has_abstract": result.has_abstract,
        })
        metadata_sources = dict(document.metadata.get("metadata_sources") or {})
        metadata_sources.update({
            "abstract": result.abstract_source,
            "keywords": result.keywords_source,
        })
        document.metadata["metadata_sources"] = metadata_sources

        return result

    def _extract_layout_abstract(
        self, document: Document
    ) -> Optional[LayoutAbstractExtraction]:
        """Use PDF layout only when the source file is available and readable."""
        source = document.metadata.get("source")
        if not source:
            return None
        try:
            return self._layout_extractor.extract(Path(str(source)))
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("版面感知摘要提取失败，回退到线性文本规则: %s", exc)
            return None

    def _extract_abstract(self, text: str) -> Optional[str]:
        """从文本中提取Abstract - 策略1：标准模式（有Abstract标签）"""
        lines = []
        for line in text.split('\n'):
            page_match = re.match(r'^\[Page\s+(\d+)\]\s*$', line.strip(), re.I)
            if page_match and int(page_match.group(1)) > 2:
                break
            lines.append(line)

        paragraph = []
        in_abstract = False

        for line in lines:
            stripped = line.strip()

            # 检测Abstract开始
            abstract_start = False
            for pattern in self.ABSTRACT_PATTERNS:
                match = re.match(pattern, stripped)
                if match:
                    abstract_start = True
                    in_abstract = True
                    # 同行内容只接受显式标点后的捕获组。
                    after_title = next(
                        (group.strip() for group in match.groups() if group), ""
                    )
                    if after_title:
                        paragraph.append(after_title)
                    break

            # 跳过页眉/页脚（但如果已经在摘要中则不跳过）
            if not in_abstract and self._is_header_line(stripped):
                continue

            if in_abstract and not abstract_start:
                # Background/Methods/Results 可能是结构化摘要的小标题，
                # 只有 Introduction/Keywords 才作为可靠的摘要结束边界。
                if self.ABSTRACT_END_PATTERN.match(stripped):
                    break
                if stripped:
                    paragraph.append(stripped)
                elif len('\n'.join(paragraph)) > 100:
                    break

        result = '\n'.join(paragraph) if paragraph and len('\n'.join(paragraph)) > 100 else None
        return result

    def _extract_abstract_fallback(self, text: str) -> Optional[str]:
        """兼容旧调用方，仅返回 fallback 摘要正文。"""
        abstract, _is_truncated = self._extract_abstract_fallback_details(text)
        return abstract

    def _extract_abstract_fallback_details(
        self, text: str
    ) -> Tuple[Optional[str], bool]:
        """
        从文本中提取Abstract - 策略2：Fallback模式（无Abstract标签）
        适用于Nature/Scientific Reports、Frontiers、JCI等期刊
        这些期刊的PDF直接以正文开始，没有"Abstract"标签
        """
        # 无标题摘要只允许从 front matter 中选取，绝不能扫描整篇论文。
        front_matter_lines = []
        for line in text.split('\n'):
            page_match = re.match(r'^\[Page\s+(\d+)\]\s*$', line.strip(), re.I)
            if page_match and int(page_match.group(1)) > 2:
                break
            front_matter_lines.append(line)
        lines = front_matter_lines

        # 找到正文开始的索引（Introduction/Background）
        content_end = len(lines)
        for i, line in enumerate(lines):
            if self.BODY_HEADING_PATTERN.match(line.strip()):
                content_end = i
                break

        # 无标题版式以第一个“连续学术正文行”为候选起点；标题、作者、
        # 机构、DOI 和版权信息不能进入论文级检索表示。若 Introduction
        # 之前没有可信候选，则宁可返回 unavailable，也不伪造摘要。
        content_start: Optional[int] = None
        for i, line in enumerate(lines[:content_end]):
            if self._looks_like_front_matter_prose(line):
                content_start = i
                break
        if content_start is None:
            return None, False

        # 提取Abstract候选内容
        abstract_lines = []
        for i in range(content_start, content_end):
            line = lines[i].strip()
            if line and len(line) > 30:  # 过滤掉太短的行
                abstract_lines.append(line)

        if abstract_lines:
            abstract_text = ' '.join(abstract_lines)
            if len(abstract_text) > 100:
                is_truncated = len(abstract_text) > 2000
                return abstract_text[:2000], is_truncated  # 安全上限，状态必须外显

        return None, False

    def _looks_like_front_matter_prose(self, line: str) -> bool:
        """保守识别无标题摘要的首个正文行。"""
        stripped = line.strip()
        words = stripped.split()
        if len(stripped) < 60 or len(words) < 9:
            return False
        if self.FRONT_MATTER_NON_PROSE_PATTERN.search(stripped):
            return False
        if sum(character.isdigit() for character in stripped) >= 4:
            return False
        alpha_count = sum(character.isalpha() for character in stripped)
        return alpha_count / max(len(stripped), 1) >= 0.65

    def _is_header_line(self, line: str) -> bool:
        """判断是否为页眉/页脚等非内容行"""
        if not line:
            return True
        # 只跳过纯页码行
        if re.match(r'^\s*\d+\s*$', line):
            return True
        return False

    def _infer_keywords_with_llm(self, abstract: str) -> Optional[List[str]]:
        """使用LLM从Abstract推断Keywords"""
        if not self.llm:
            return None

        prompt = PromptTemplate.from_template(
            """从以下学术论文摘要中提取5-8个关键词。

要求：
1. 每个关键词应该是该领域的研究热点或核心技术
2. 用逗号分隔
3. 只返回关键词，不要其他解释

摘要：
{abstract}

关键词："""
        )

        try:
            response = self.llm.predict(prompt.format(abstract=abstract))
            return self._parse_keywords_response(response)
        except Exception as e:
            logger.warning(f"LLM关键词推断失败: {e}")
            return None

    def _parse_keywords_response(self, response: str) -> Optional[List[str]]:
        """解析LLM返回的关键词"""
        response = response.strip()
        keywords = re.split(r'[,，;；\n]', response)
        keywords = [k.strip() for k in keywords if k.strip()]
        keywords = [k for k in keywords if 2 <= len(k) <= 30]
        return keywords[:8] if keywords else None

    def _extract_keywords_from_text(self, text: str) -> List[str]:
        """基于词频提取关键词（无LLM时的降级方案）"""
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())

        stop_words = {
            'this', 'that', 'with', 'from', 'have', 'been',
            'were', 'they', 'their', 'which', 'about', 'would',
            'could', 'should', 'more', 'most', 'into', 'also',
            'such', 'than', 'then', 'these', 'those', 'between'
        }

        word_freq = {}
        for word in words:
            if word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1

        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:8]]


# =============================================================================
# 文档分块器
# =============================================================================

@dataclass
class _SectionBlock:
    """一个从 PDF 结构中识别出的逻辑章节。"""

    title: Optional[str]
    source: str
    parts: List[Tuple[int, str]] = field(default_factory=list)


class DocumentChunker:
    """RAGFlow paper chunker for PDFs,with a legacy text fallback.

    PB5R1 PDFs carry structured ``metadata["pdf_sections"]``.  Those records
    now take the complete RAGFlow paper path.  The old flattened-text path is
    retained only for non-PDF/legacy documents that do not have this contract.
    """

    PAGE_MARKER_RE = re.compile(r"^\[Page\s+(\d+)\]\s*$", re.I)
    NUMBERED_HEADING_RE = re.compile(
        r"^(?:(?:\d+[.)])|(?:\d+(?:\.\d+)+)|(?:[IVXLC]+[.)]))\s+(.{1,100})$",
        re.I,
    )
    COMMON_SECTION_NAMES = {
        "abstract", "摘要", "introduction", "background", "related work",
        "literature review", "materials and methods", "material and methods",
        "methods", "method", "methodology", "study design", "participants",
        "results", "findings", "discussion", "conclusion", "conclusions",
        "limitations", "acknowledgements", "acknowledgments",
        "supplementary material", "data availability", "data availability statement",
        "conflict of interest", "conflict of interest statement",
        "funding", "author contributions", "ethics statement",
    }
    REFERENCE_SECTION_NAMES = {"references", "reference", "bibliography"}
    # M9.4: corpus-confirmed standalone headings that cannot be added to the
    # case-insensitive COMMON_SECTION_NAMES set without turning observed
    # front-matter/prose values (REVIEW/review) into false boundaries.
    CORPUS_CONFIRMED_EXACT_SECTION_HEADINGS = {
        "Result",
        "Introduction And Background",
        "Review",
    }

    # 为兼容原审计脚本保留；实际 M1 章节识别由 _detect_heading 完成。
    SECTION_PATTERNS = [
        r"(?i)^(?:abstract|摘要)\s*$",
        r"(?i)^(?:introduction|background|related work)\s*$",
        r"(?i)^(?:materials? and methods?|methods?|methodology)\s*$",
        r"(?i)^(?:results?|findings?)\s*$",
        r"(?i)^(?:discussion|conclusions?)\s*$",
        r"(?i)^(?:references?|bibliography)\s*$",
        r"(?i)^\d+(?:\.\d+)*[.)]?\s+[\w -]{1,100}$",
    ]

    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or DEFAULT_CONFIG.chunking

    def chunk(self, document: Document) -> Dict[str, List[Chunk]]:
        """按 paper -> section -> paragraph 建立可回溯的三层结构。"""
        structured_sections = document.metadata.get("pdf_sections")
        if isinstance(structured_sections, list) and structured_sections:
            return self._chunk_ragflow_pdf(document, structured_sections)

        result: Dict[str, List[Chunk]] = {
            "abstract_keywords": [], "paragraph": [], "section": []
        }
        pages = self._parse_pages(document.page_content)
        sections = self._extract_sections(pages)

        abstract = document.metadata.get("abstract")
        keywords = document.metadata.get("keywords", [])
        if abstract:
            keywords_str = ", ".join(keywords) if keywords else ""
            content = f"Keywords: {keywords_str}\n\nAbstract: {abstract}"
            paper_id = self._paper_id(document)
            chunk_id = f"{paper_id}:abstract"
            abstract_pages = self._find_text_pages(abstract, pages)
            explicit_start = document.metadata.get("abstract_page_start")
            explicit_end = document.metadata.get("abstract_page_end")
            if (
                isinstance(explicit_start, int)
                and isinstance(explicit_end, int)
                and explicit_start >= 1
                and explicit_end >= explicit_start
            ):
                abstract_pages = (explicit_start, explicit_end)
            metadata = self._base_metadata(document)
            metadata.update({
                "chunk_id": chunk_id,
                "evidence_id": chunk_id,
                "parent_id": paper_id,
                "chunk_type": "abstract_keywords",
                "chunk_index": 0,
                "pdf_page_start": abstract_pages[0],
                "pdf_page_end": abstract_pages[1],
                "section_title": "Abstract",
                "section_source": "extracted_abstract",
                "keywords": keywords,
                "keywords_source": document.metadata.get("keywords_source"),
                "abstract_source": document.metadata.get("abstract_source", "unknown"),
                "abstract_is_truncated": bool(
                    document.metadata.get("abstract_is_truncated", False)
                ),
                "abstract_extraction_method": document.metadata.get(
                    "abstract_extraction_method", "unavailable"
                ),
            })
            result["abstract_keywords"].append(
                Chunk(content, chunk_id, "abstract_keywords", metadata)
            )

        paragraph_index = 0
        for section_index, section in enumerate(sections):
            for part_index, section_part in enumerate(
                self._split_section(section, self.config.section_max_size)
            ):
                section_id = f"{self._paper_id(document)}:section:{section_index:04d}:{part_index:02d}"
                paragraph_chunks = self._create_section_paragraphs(
                    document, section_part, section_id, paragraph_index
                )
                paragraph_index += len(paragraph_chunks)
                if not paragraph_chunks:
                    continue
                result["paragraph"].extend(paragraph_chunks)
                result["section"].append(
                    self._make_section_chunk(
                        document, section_part, section_id, section_index,
                        part_index, paragraph_chunks
                    )
                )

        return result

    def _chunk_ragflow_pdf(
        self, document: Document, structured_sections: List[Dict[str, Any]]
    ) -> Dict[str, List[Chunk]]:
        """Build the isolated RAGFlow paper-compatible three-index payload.

        RAGFlow itself emits one chunk stream.  The application still expects
        three index keys,so each source-aligned RAGFlow chunk is exposed as a
        paragraph child and a same-sized section compatibility document.  This
        avoids reviving the old 2000-character section aggregation.
        """
        result: Dict[str, List[Chunk]] = {
            "abstract_keywords": [], "paragraph": [], "section": []
        }
        paper_id = self._paper_id(document)
        pages = self._parse_pages(document.page_content)
        abstract = document.metadata.get("abstract")
        keywords = document.metadata.get("keywords", [])
        if abstract:
            chunk_id = f"{paper_id}:abstract"
            abstract_pages = self._find_text_pages(abstract, pages)
            explicit_start = document.metadata.get("abstract_page_start")
            explicit_end = document.metadata.get("abstract_page_end")
            if (
                isinstance(explicit_start, int)
                and isinstance(explicit_end, int)
                and explicit_start >= 1
                and explicit_end >= explicit_start
            ):
                abstract_pages = (explicit_start, explicit_end)
            metadata = self._base_metadata(document)
            metadata.update({
                "chunk_id": chunk_id,
                "evidence_id": chunk_id,
                "parent_id": paper_id,
                "chunk_type": "abstract_keywords",
                "chunk_index": 0,
                "pdf_page_start": abstract_pages[0],
                "pdf_page_end": abstract_pages[1],
                "section_title": "Abstract",
                "section_source": "extracted_abstract",
                "keywords": keywords,
                "keywords_source": document.metadata.get("keywords_source"),
                "abstract_source": document.metadata.get("abstract_source", "unknown"),
                "abstract_is_truncated": bool(document.metadata.get("abstract_is_truncated", False)),
                "abstract_extraction_method": document.metadata.get("abstract_extraction_method", "unavailable"),
                "chunking_pipeline": RAGFLOW_CHUNKING_VERSION,
            })
            keywords_str = ", ".join(keywords) if keywords else ""
            result["abstract_keywords"].append(
                Chunk(
                    f"Keywords: {keywords_str}\n\nAbstract: {abstract}",
                    chunk_id,
                    "abstract_keywords",
                    metadata,
                )
            )

        ragflow_chunks = RAGFlowPaperChunker().chunk_sections(
            structured_sections,
            outline=document.metadata.get("pdf_outline") or [],
        )
        for chunk_index, source_chunk in enumerate(ragflow_chunks):
            stable = source_chunk.stable_suffix()
            section_id = f"{paper_id}:ragflow-section:{stable}"
            paragraph_id = f"{paper_id}:ragflow-chunk:{stable}"
            shared = self._base_metadata(document)
            shared.update({
                "section_id": section_id,
                "section_title": source_chunk.section_title,
                "section_source": "ragflow_title_group",
                "ragflow_section_number": source_chunk.section_id,
                "pdf_page_start": source_chunk.page_start,
                "pdf_page_end": source_chunk.page_end,
                "pdf_bboxes": source_chunk.bboxes,
                "pdf_positions": source_chunk.positions,
                "source_block_ids": source_chunk.source_block_ids,
                "layout_types": source_chunk.layout_types,
                "doc_type": source_chunk.doc_type,
                "ocr": source_chunk.ocr,
                "tokenizer": "cl100k_base",
                "token_count": source_chunk.token_count,
                "chunk_token_cap": 512,
                "source_record_count": source_chunk.source_record_count,
                "chunking_pipeline": RAGFLOW_CHUNKING_VERSION,
            })

            paragraph_metadata = dict(shared)
            paragraph_metadata.update({
                "chunk_id": paragraph_id,
                "evidence_id": paragraph_id,
                "parent_id": section_id,
                "chunk_type": "paragraph",
                "chunk_index": chunk_index,
                "is_split": source_chunk.token_count >= 512,
            })
            paragraph = Chunk(
                source_chunk.text, paragraph_id, "paragraph", paragraph_metadata
            )
            result["paragraph"].append(paragraph)

            section_metadata = dict(shared)
            section_metadata.update({
                "chunk_id": section_id,
                "evidence_id": section_id,
                "parent_id": paper_id,
                "chunk_type": "section",
                "chunk_index": chunk_index,
                "section_part_index": 0,
                "child_chunks": [paragraph_id],
                "num_child_chunks": 1,
            })
            result["section"].append(
                Chunk(source_chunk.text, section_id, "section", section_metadata)
            )
        return result

    def _parse_pages(self, text: str) -> List[Tuple[int, str]]:
        """把兼容格式的 page_content 还原成页级文本。"""
        pages: List[Tuple[int, str]] = []
        page_number: Optional[int] = None
        buffer: List[str] = []
        for line in text.splitlines():
            marker = self.PAGE_MARKER_RE.match(line.strip())
            if marker:
                if page_number is not None:
                    pages.append((page_number, "\n".join(buffer).strip()))
                page_number = int(marker.group(1))
                buffer = []
            else:
                buffer.append(line)
        if page_number is not None:
            pages.append((page_number, "\n".join(buffer).strip()))
        if not pages and text.strip():
            pages.append((1, text.strip()))
        return pages

    def _extract_sections(self, pages: List[Tuple[int, str]]) -> List[_SectionBlock]:
        """按真实标题切分章节，并在无标题时显式标记 fallback。"""
        sections: List[_SectionBlock] = []
        current = _SectionBlock(None, "fallback_front_matter")
        line_buffer: List[str] = []
        buffer_page: Optional[int] = None

        def flush_lines() -> None:
            nonlocal line_buffer, buffer_page
            text = "\n".join(line_buffer).strip()
            if text and buffer_page is not None:
                current.parts.append((buffer_page, text))
            line_buffer = []
            buffer_page = None

        def flush_section() -> None:
            if current.parts and any(text.strip() for _, text in current.parts):
                sections.append(
                    _SectionBlock(current.title, current.source, list(current.parts))
                )

        for page_number, page_text in pages:
            for raw_line in page_text.splitlines():
                line = raw_line.strip()
                heading = self._detect_heading(line)
                if heading:
                    if (
                        current.source == "pdf_heading"
                        and self._normalize_heading(current.title or "")
                        == self._normalize_heading(heading)
                    ):
                        # 期刊页眉经常在每页重复当前章节名；它不是新章节。
                        continue
                    flush_lines()
                    flush_section()
                    if self._normalize_heading(heading) in self.REFERENCE_SECTION_NAMES:
                        return sections
                    current = _SectionBlock(heading, "pdf_heading")
                    continue
                if buffer_page is not None and buffer_page != page_number:
                    flush_lines()
                if buffer_page is None:
                    buffer_page = page_number
                line_buffer.append(raw_line)
            flush_lines()

        flush_section()
        if sections:
            return sections
        fallback_parts = [(page, text) for page, text in pages if text.strip()]
        return [_SectionBlock(None, "fallback_page", fallback_parts)] if fallback_parts else []

    def _detect_heading(self, line: str) -> Optional[str]:
        """识别短且独立的学术章节标题，避免把正文句子当标题。"""
        if not line or len(line) > 120:
            return None
        clean = re.sub(r"\s+", " ", line).strip(" :-–—")
        if clean in self.CORPUS_CONFIRMED_EXACT_SECTION_HEADINGS:
            return clean
        normalized = self._normalize_heading(clean)
        if normalized in self.COMMON_SECTION_NAMES | self.REFERENCE_SECTION_NAMES:
            return self._display_heading(clean)

        numbered = self.NUMBERED_HEADING_RE.match(clean)
        if numbered:
            candidate = numbered.group(1).strip(" :-–—")
            first_alpha = next((char for char in candidate if char.isalpha()), "")
            if (
                first_alpha.isupper()
                and "," not in candidate
                and ";" not in candidate
                and not re.match(r"^[A-Z][A-Za-z'’-]+\s+[A-Z]{1,4}\.", candidate)
                and not re.match(r"(?i)^(?:figure|table|fig\.?|supplement)\b", candidate)
                and self._looks_like_heading(candidate)
                and self._has_title_case_shape(candidate)
            ):
                return candidate
        return None

    def _looks_like_heading(self, text: str) -> bool:
        words = text.split()
        return (
            1 <= len(words) <= 14
            and not re.search(r"[.!?。！？]$", text)
            and sum(char.isalpha() for char in text) >= 3
        )

    def _has_title_case_shape(self, text: str) -> bool:
        """过滤编号表格行和被截断正文，只保留标题形态的候选。"""
        stop_words = {
            "a", "an", "the", "of", "in", "on", "and", "or", "for",
            "to", "with", "via", "by", "from", "as", "at",
        }
        words = re.findall(r"[A-Za-z][A-Za-z-]*", text)
        significant = [word for word in words if word.lower() not in stop_words]
        if not significant:
            return False
        title_like = sum(word[0].isupper() for word in significant)
        return title_like / len(significant) >= 0.5

    def _normalize_heading(self, heading: str) -> str:
        without_number = re.sub(
            r"^(?:(?:\d+(?:\.\d+)*)|(?:[IVXLC]+))[.)]?\s+", "", heading, flags=re.I
        )
        return re.sub(r"\s+", " ", without_number).strip(" :-–—").lower()

    def _display_heading(self, heading: str) -> str:
        normalized = self._normalize_heading(heading)
        if normalized == "摘要":
            return "摘要"
        return " ".join(word.capitalize() for word in normalized.split())

    def _split_section(self, section: _SectionBlock, max_size: int) -> List[_SectionBlock]:
        """仅在章节超过上限时拆分，拆分后仍保留同一真实标题。"""
        parts: List[_SectionBlock] = []
        current: List[Tuple[int, str]] = []
        current_size = 0
        for page, text in section.parts:
            for piece in self._split_text(text, max_size):
                separator = 2 if current else 0
                if current and current_size + separator + len(piece) > max_size:
                    parts.append(_SectionBlock(section.title, section.source, current))
                    current = []
                    current_size = 0
                current.append((page, piece))
                current_size += len(piece) + (2 if len(current) > 1 else 0)
        if current:
            parts.append(_SectionBlock(section.title, section.source, current))
        return parts

    def _split_text(self, text: str, max_size: int) -> List[str]:
        """优先按段落和句子边界拆分，最后才按字符硬切。"""
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        if len(paragraphs) == 1:
            paragraphs = [part.strip() for part in text.splitlines() if part.strip()]
        pieces: List[str] = []
        for paragraph in paragraphs:
            if len(paragraph) <= max_size:
                pieces.append(paragraph)
                continue
            sentences = [
                sentence.strip() for sentence in
                re.split(r"(?<=[.!?。！？])\s+", paragraph) if sentence.strip()
            ]
            buffer = ""
            for sentence in sentences:
                if len(sentence) > max_size:
                    if buffer:
                        pieces.append(buffer)
                        buffer = ""
                    pieces.extend(
                        sentence[start:start + max_size]
                        for start in range(0, len(sentence), max_size)
                    )
                elif not buffer:
                    buffer = sentence
                elif len(buffer) + 1 + len(sentence) <= max_size:
                    buffer = f"{buffer} {sentence}"
                else:
                    pieces.append(buffer)
                    buffer = sentence
            if buffer:
                pieces.append(buffer)
        return pieces

    def _create_section_paragraphs(
        self, document: Document, section: _SectionBlock,
        section_id: str, start_index: int
    ) -> List[Chunk]:
        """在单个 parent section 内创建 paragraph children。"""
        chunks: List[Chunk] = []
        buffer: List[Tuple[int, str]] = []
        buffer_size = 0

        def flush() -> None:
            nonlocal buffer, buffer_size
            if not buffer:
                return
            chunks.append(
                self._make_paragraph_chunk(
                    document, section, section_id, buffer, start_index + len(chunks)
                )
            )
            buffer = []
            buffer_size = 0

        for page, text in section.parts:
            for piece in self._split_text(text, self.config.paragraph_max_size):
                separator = 2 if buffer else 0
                if buffer and buffer_size + separator + len(piece) > self.config.paragraph_max_size:
                    flush()
                buffer.append((page, piece))
                buffer_size += len(piece) + (2 if len(buffer) > 1 else 0)
        flush()
        return chunks

    def _make_paragraph_chunk(
        self, document: Document, section: _SectionBlock, section_id: str,
        parts: List[Tuple[int, str]], chunk_index: int
    ) -> Chunk:
        content = "\n\n".join(text for _, text in parts).strip()
        chunk_id = f"{self._paper_id(document)}:paragraph:{chunk_index:05d}"
        pages = [page for page, _ in parts]
        metadata = self._base_metadata(document)
        metadata.update({
            "chunk_id": chunk_id,
            "evidence_id": chunk_id,
            "parent_id": section_id,
            "section_id": section_id,
            "chunk_type": "paragraph",
            "chunk_index": chunk_index,
            "pdf_page_start": min(pages),
            "pdf_page_end": max(pages),
            "section_title": section.title,
            "section_source": section.source,
            "is_split": len(parts) == 1 and len(parts[0][1]) >= self.config.paragraph_max_size,
        })
        return Chunk(content, chunk_id, "paragraph", metadata)

    def _make_section_chunk(
        self, document: Document, section: _SectionBlock, section_id: str,
        section_index: int, part_index: int, children: List[Chunk]
    ) -> Chunk:
        body = "\n\n".join(text for _, text in section.parts).strip()
        content = f"{section.title}\n\n{body}" if section.title else body
        pages = [page for page, _ in section.parts]
        metadata = self._base_metadata(document)
        metadata.update({
            "chunk_id": section_id,
            "evidence_id": section_id,
            "parent_id": self._paper_id(document),
            "section_id": section_id,
            "chunk_type": "section",
            "chunk_index": section_index,
            "section_part_index": part_index,
            "pdf_page_start": min(pages),
            "pdf_page_end": max(pages),
            "section_title": section.title,
            "section_source": section.source,
            "child_chunks": [child.chunk_id for child in children],
            "num_child_chunks": len(children),
        })
        return Chunk(content, section_id, "section", metadata)

    def _base_metadata(self, document: Document) -> Dict[str, Any]:
        """所有索引共享的论文级字段；旧字段保留以兼容现有调用方。"""
        metadata = document.metadata
        return {
            "paper_id": self._paper_id(document),
            "title": metadata.get("title") or metadata.get("filename") or "unknown",
            "title_source": metadata.get("title_source", "unknown"),
            "authors": list(metadata.get("authors") or []),
            "author": metadata.get("author"),
            "authors_source": metadata.get("authors_source", "unknown"),
            "doi": metadata.get("doi"),
            "doi_source": metadata.get("doi_source", "unknown"),
            "source": metadata.get("source"),
            "document_hash": metadata.get("document_hash"),
            "corpus_relative_path": metadata.get("corpus_relative_path"),
            "parent_paper": metadata.get("filename"),
            "category": metadata.get("category"),
            "year": metadata.get("year"),
            "year_source": metadata.get("year_source", "unknown"),
            "metadata_sources": dict(metadata.get("metadata_sources") or {}),
            "metadata_version": METADATA_RULE_VERSION,
        }

    def _paper_id(self, document: Document) -> str:
        paper_id = document.metadata.get("paper_id")
        if paper_id:
            return str(paper_id)
        fallback = document.metadata.get("filename") or document.page_content
        digest = hashlib.sha256(str(fallback).encode("utf-8")).hexdigest()
        return f"paper_{digest[:16]}"

    def _find_text_pages(
        self, needle: str, pages: List[Tuple[int, str]]
    ) -> Tuple[Optional[int], Optional[int]]:
        """为提取出的摘要提供确定页码；无法定位时返回未知。"""
        normalized_needle = re.sub(r"\s+", " ", needle).strip().lower()
        probe = normalized_needle[:120]
        for page_number, text in pages:
            normalized_page = re.sub(r"\s+", " ", text).lower()
            if probe and probe in normalized_page:
                return page_number, page_number

        # 多栏 PDF 的文本提取顺序可能使同一页的摘要变成非连续文本，
        # 因而字符子串无法精确匹配。摘要本身来自该 PDF，可以使用词项覆盖率
        # 选择证据最强的页；阈值不足时仍返回未知，不伪造页码。
        needle_tokens = set(re.findall(r"[a-z0-9]{3,}", normalized_needle))
        best_page: Optional[int] = None
        best_overlap = 0
        for page_number, text in pages:
            page_tokens = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
            overlap = len(needle_tokens & page_tokens)
            if overlap > best_overlap:
                best_page = page_number
                best_overlap = overlap
        minimum_overlap = min(8, max(4, len(needle_tokens) // 10))
        if best_page is not None and best_overlap >= minimum_overlap:
            return best_page, best_page
        return None, None
