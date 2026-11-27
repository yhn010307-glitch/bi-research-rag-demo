"""
BI_Research 检索优化模块
负责问题路由、元数据过滤和分层检索

架构决策参考:
- Enhanced Card: BI_Research索引构建与检索优化模块架构决策.md
- D3: 分层检索 + 元数据过滤
- D4: 规则路由 + 嵌入相似度兜底
- D5: year范围 + keywords_source质量过滤
"""

import logging
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from langchain_core.documents import Document

from ..rag_contracts import (
    Citation,
    ContractValidationError,
    Evidence,
    EvidenceProvenance,
    IndexType,
    RetrievalRequest,
    RetrievalResponse,
    TaskType,
)
from .evidence_reranker import LazyCrossEncoderPairScorer
from .online_retrieval import (
    DashScopeQueryTransformProvider,
    InvalidEvidenceMetadataError,
    OnlineRetrievalPipeline,
    OnlineRetrievalSettings,
    QueryProcessor,
)

logger = logging.getLogger(__name__)


class AcademicQueryRouter:
    """
    学术问答路由器 - 将7类问题路由到最优索引

    架构决策:
    - D4: 规则路由 + 嵌入相似度兜底
    - 7类问题明确，规则路由足够
    - 嵌入相似度兜底处理边界情况

    问题类型 → 索引映射:
    - 概念解释 → abstract_keywords
    - 文献推荐 → abstract_keywords
    - 热点探测 → abstract_keywords
    - 技术细节 → paragraph
    - 技术总结 → abstract_keywords
    - 通用问答 → paragraph
    - 文章理解 → paragraph
    """

    # 规则路由模式
    RULE_PATTERNS: Dict[str, List[str]] = {
        '概念解释': ['什么是', '定义', '解释', '的概念', '是什么', 'explain', 'definition', 'what is'],
        '文献推荐': ['推荐', '相关', '类似', '相似研究', '推荐几篇', 'recommend', 'related papers'],
        '热点探测': ['热点', '趋势', '最新进展', '前沿', '研究热点', 'hotspot', 'trend', 'latest'],
        '技术细节': ['方法', '实验', '如何做', '步骤', '怎么做的', 'method', 'experiment', 'procedure'],
        '技术总结': ['方法有哪些', '技术总结', '常用方法', '总结一下', 'methods available'],
        '文章理解': ['主要贡献', '内容概述', '核心观点', '这篇论文', 'main contribution'],
    }

    # 7类问题 → 索引映射
    QUESTION_TYPE_MAP: Dict[str, str] = {
        '概念解释': 'abstract_keywords',
        '文献推荐': 'abstract_keywords',
        '热点探测': 'abstract_keywords',
        '技术细节': 'paragraph',
        '技术总结': 'abstract_keywords',
        '通用问答': 'paragraph',
        '文章理解': 'paragraph',
    }

    # 嵌入相似度路由描述
    EMBEDDING_ROUTE_DESCRIPTIONS: Dict[str, List[str]] = {
        '核心检索': [
            '概念解释类问题，如"什么是脑肠轴"',
            '文献推荐类问题，如"推荐相关论文"',
            '研究热点和趋势问题',
            '技术方法总结问题'
        ],
        '段落检索': [
            '详细的技术问题',
            '需要深入了解的问题',
            '方法和实现细节问题',
            '论文内容和贡献问题'
        ],
    }

    # 嵌入路由映射
    EMBEDDING_ROUTE_MAP: Dict[str, str] = {
        '核心检索': 'abstract_keywords',
        '段落检索': 'paragraph',
    }

    # 章节级上下文必须在七类通用规则之前判断，否则“概述这篇论文”会被
    # 旧的文章理解规则提前路由到 paragraph。
    SECTION_CONTEXT_PATTERNS = (
        '章节', '完整上下文', '整节', '全文脉络', 'section context',
        'methods 与 results', 'methods and results',
    )

    def __init__(self, embeddings=None):
        """
        初始化路由器

        Args:
            embeddings: Embeddings模型（用于嵌入相似度路由）
        """
        self.embeddings = embeddings
        self._embedding_model = None
        self._route_embeddings: Optional[Dict[str, np.ndarray]] = None

    def route(self, question: str) -> str:
        """
        将问题路由到最优索引

        Args:
            question: 用户问题

        Returns:
            索引名称 (abstract_keywords / paragraph / section)
        """
        if not question:
            logger.warning("问题为空，使用默认索引paragraph")
            return 'paragraph'

        question_lower = question.lower()
        if any(pattern in question_lower for pattern in self.SECTION_CONTEXT_PATTERNS):
            logger.debug("章节上下文规则命中 -> section")
            return 'section'

        # 1. 规则路由（优先）
        question_type = self._rule_route(question)
        if question_type:
            index_name = self.QUESTION_TYPE_MAP.get(question_type, 'paragraph')
            logger.debug(f"规则路由命中: '{question_type}' -> {index_name}")
            return index_name

        # 2. 嵌入相似度兜底
        embedding_route = self._embedding_route(question)
        if embedding_route:
            logger.debug(f"嵌入路由命中: {embedding_route}")
            return embedding_route

        # 3. 降级：默认段落索引
        logger.debug(f"无匹配，使用默认索引paragraph")
        return 'paragraph'

    def get_question_type(self, question: str) -> str:
        """
        获取问题类型

        Args:
            question: 用户问题

        Returns:
            问题类型
        """
        if not question:
            return '通用问答'

        for qtype, patterns in self.RULE_PATTERNS.items():
            if any(pattern in question.lower() for pattern in patterns):
                return qtype

        return '通用问答'

    def _rule_route(self, question: str) -> Optional[str]:
        """
        规则路由

        Args:
            question: 用户问题

        Returns:
            问题类型，未命中返回None
        """
        question_lower = question.lower()

        for qtype, patterns in self.RULE_PATTERNS.items():
            for pattern in patterns:
                if pattern.lower() in question_lower:
                    return qtype

        return None

    def _embedding_route(self, question: str) -> Optional[str]:
        """
        嵌入相似度路由（兜底）

        Args:
            question: 用户问题

        Returns:
            索引名称，未命中返回None
        """
        if self.embeddings is None:
            return None

        try:
            # 计算问题的嵌入
            query_emb = self.embeddings.embed_query(question)

            # 预计算路由描述的嵌入（如果还没有）
            if self._route_embeddings is None:
                self._route_embeddings = {}
                for route_name, descriptions in self.EMBEDDING_ROUTE_DESCRIPTIONS.items():
                    embs = self.embeddings.embed_documents(descriptions)
                    self._route_embeddings[route_name] = np.mean(embs, axis=0)

            # 计算与各路由的相似度
            scores = {}
            for route_name, route_emb in self._route_embeddings.items():
                score = np.dot(query_emb, route_emb) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(route_emb) + 1e-10
                )
                scores[route_name] = score

            # 选择得分最高的路由
            best_route = max(scores, key=scores.get)
            best_score = scores[best_route]

            # 阈值判断
            if best_score > 0.5:
                return self.EMBEDDING_ROUTE_MAP.get(best_route)

            return None

        except Exception as e:
            logger.warning(f"嵌入路由计算失败: {e}")
            return None

    def get_index_name(self, question_type: str) -> str:
        """
        获取问题类型对应的索引名

        Args:
            question_type: 问题类型

        Returns:
            索引名称
        """
        return self.QUESTION_TYPE_MAP.get(question_type, 'paragraph')


class MetadataFilter:
    """
    元数据过滤器 - 从问题中提取元数据过滤条件

    架构决策:
    - D5: year范围 + keywords_source质量过滤
    - 支持年份范围过滤和质量过滤

    支持的过滤维度:
    - year: 年份范围 ($gte, $lte)
    - keywords_source: Keywords来源 (original/llm_inferred)
    - category: 研究类别
    """

    # 年份提取正则
    YEAR_PATTERN = re.compile(r'(20[0-2]\d)\s*年?')

    # 模糊时间词映射
    FUZZY_TIME_MAPPING = {
        '最新': (2022, 2026),
        '最近': (2022, 2026),
        '近年来': (2020, 2026),
        'recent': (2022, 2026),
        'latest': (2022, 2026),
    }

    # 质量要求词
    QUALITY_WORDS = ['高质量', '权威', '可靠', 'original', '高质量的']

    def __init__(self):
        """初始化过滤器"""
        pass

    def extract_from_query(self, question: str) -> Optional[Dict[str, Any]]:
        """
        从问题中提取元数据过滤条件

        Args:
            question: 用户问题

        Returns:
            过滤条件字典，如果无过滤条件返回None

        示例:
            "2022年以后的高质量论文" -> {"year": {"$gte": 2022}, "keywords_source": "original"}
            "关于肠脑轴的最新研究" -> {"year": {"$gte": 2022, "$lte": 2026}}
        """
        filters = {}

        # 1. 提取年份
        year_filter = self._extract_year(question)
        if year_filter:
            filters['year'] = year_filter

        # 2. 提取质量要求
        quality_filter = self._extract_quality(question)
        if quality_filter:
            filters['keywords_source'] = quality_filter

        return filters if filters else None

    def _extract_year(self, question: str) -> Optional[Dict[str, int]]:
        """
        从问题中提取年份过滤条件

        Args:
            question: 用户问题

        Returns:
            年份过滤字典，未找到返回None
        """
        # 匹配具体年份
        years = self.YEAR_PATTERN.findall(question)

        if len(years) >= 2:
            # 年份范围：2020-2024
            return {"$gte": int(years[0]), "$lte": int(years[1])}
        elif len(years) == 1:
            # 单一年份
            return int(years[0])

        # 匹配模糊时间词
        for fuzzy_word, year_range in self.FUZZY_TIME_MAPPING.items():
            if fuzzy_word in question.lower():
                return {"$gte": year_range[0], "$lte": year_range[1]}

        return None

    def _extract_quality(self, question: str) -> Optional[str]:
        """
        从问题中提取质量要求

        Args:
            question: 用户问题

        Returns:
            keywords_source值
        """
        for word in self.QUALITY_WORDS:
            if word in question:
                return 'original'

        return None

    def build_filter(
        self,
        year_range: Optional[Tuple[int, int]] = None,
        year: Optional[int] = None,
        keywords_source: Optional[str] = None,
        category: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        手动构建过滤条件

        Args:
            year_range: 年份范围 (start, end)
            year: 单一年份
            keywords_source: Keywords来源
            category: 研究类别

        Returns:
            过滤条件字典
        """
        filters = {}

        if year_range:
            filters['year'] = {"$gte": year_range[0], "$lte": year_range[1]}
        elif year:
            filters['year'] = year

        if keywords_source:
            filters['keywords_source'] = keywords_source

        if category:
            filters['category'] = category

        return filters if filters else None


class AcademicRetrievalModule:
    """
    学术检索模块 - 整合分层检索、问题路由和元数据过滤

    架构决策:
    - D3: 分层检索 + 元数据过滤
    - D4: 规则路由 + 嵌入相似度兜底
    - D5: year范围 + keywords_source质量过滤

    检索流程:
    1. 问题路由 -> 确定最优索引
    2. 元数据过滤 -> 提取过滤条件
    3. 向量检索 -> 执行相似度搜索
    4. 结果返回 -> Top-K相关文档
    """

    def __init__(
        self,
        indices: Dict[str, Any],
        embeddings=None,
        config=None,
        corpus_version: str = "unversioned-m2",
    ):
        """
        初始化检索模块

        Args:
            indices: 索引字典 {
                'abstract_keywords': unified engine view,
                'paragraph': unified engine view,
                'section': unified engine view
            }
            embeddings: Embeddings模型（用于嵌入相似度路由）
            config: 配置对象
        """
        self.indices = indices
        self.config = config
        self.corpus_version = corpus_version.strip() or "unversioned-m2"

        # 初始化路由器和过滤器
        self.router = AcademicQueryRouter(embeddings)
        self.filter = MetadataFilter()

        retrieval_config = getattr(config, "retrieval", None)
        settings = OnlineRetrievalSettings(
            candidate_pool_size=int(getattr(retrieval_config, "candidate_pool_size", 64)),
            rerank_candidate_count=int(getattr(retrieval_config, "rerank_candidate_count", 64)),
            similarity_threshold=float(getattr(retrieval_config, "similarity_threshold", 0.2)),
            dense_fallback_threshold=float(getattr(retrieval_config, "dense_fallback_threshold", 0.17)),
            allow_dense_fallback=bool(getattr(retrieval_config, "allow_dense_fallback", True)),
            auto_metadata_filter=bool(getattr(retrieval_config, "auto_metadata_filter", True)),
            translation_enabled=bool(getattr(retrieval_config, "translation_enabled", False)),
            translation_target=str(getattr(retrieval_config, "translation_target", "English")),
            keyword_expansion_enabled=bool(getattr(retrieval_config, "keyword_expansion_enabled", False)),
            keyword_limit=int(getattr(retrieval_config, "keyword_limit", 3)),
            model_rerank_enabled=bool(getattr(retrieval_config, "reranker_enabled", False)),
            resolve_parents=bool(getattr(retrieval_config, "resolve_parents", True)),
            deduplicate=bool(getattr(retrieval_config, "deduplicate", True)),
        )
        provider = None
        if settings.translation_enabled or settings.keyword_expansion_enabled:
            llm_config = getattr(config, "llm", None)
            provider = DashScopeQueryTransformProvider(
                model_name=str(
                    getattr(
                        retrieval_config,
                        "query_transform_model",
                        getattr(llm_config, "model_name", "qwen3.8-max-0902"),
                    )
                ),
                api_key=str(getattr(llm_config, "api_key", "")),
            )
        reranker = None
        reranker_path = Path(str(getattr(retrieval_config, "reranker_model_path", "")))
        if settings.model_rerank_enabled and reranker_path.is_dir():
            reranker = LazyCrossEncoderPairScorer(
                reranker_path,
                device=str(getattr(retrieval_config, "reranker_device", "auto")),
                max_length=int(getattr(retrieval_config, "reranker_max_length", 512)),
                batch_size=int(getattr(retrieval_config, "reranker_batch_size", 4)),
            )
        self.online_pipeline = OnlineRetrievalPipeline(
            settings,
            query_processor=QueryProcessor(settings, provider),
            reranker=reranker,
        )

        logger.info(f"检索模块初始化完成，支持索引: {list(indices.keys())}")

    TASK_INDEX_MAP: Dict[TaskType, IndexType] = {
        TaskType.PAPER_DISCOVERY: IndexType.ABSTRACT_KEYWORDS,
        TaskType.EVIDENCE_LOOKUP: IndexType.PARAGRAPH,
        TaskType.SECTION_CONTEXT: IndexType.SECTION,
    }

    SUPPORTED_FILTERS = {
        "year", "year_from", "year_to", "keywords_source", "category",
        "paper_id", "doi", "doc_type", "chunk_type", "section_id",
        "section_title", "pdf_page_start", "pdf_page_end", "layout_types",
        "ocr", "source", "parent_id",
    }

    def retrieve_contract(self, request: RetrievalRequest) -> RetrievalResponse:
        """Run one explicit MVP retrieval request and return only public objects.

        This path intentionally does not fall back to another index and does not
        retry a failed filtered query without its filters. Either behavior could
        return plausible-looking evidence from the wrong retrieval contract.
        """

        route = self.TASK_INDEX_MAP[request.task_type]
        index_name = route.value
        index = self.indices.get(index_name)
        if index is None:
            return RetrievalResponse.unavailable(
                query=request.query,
                route=route,
                corpus_version=self.corpus_version,
                error_code="INDEX_NOT_LOADED",
                message=f"Required index '{index_name}' is unavailable.",
            )

        unsupported = set(request.filters) - self.SUPPORTED_FILTERS
        if unsupported:
            return RetrievalResponse.error(
                query=request.query,
                route=route,
                corpus_version=self.corpus_version,
                error_code="UNSUPPORTED_FILTER",
                message=f"Unsupported metadata filters: {sorted(unsupported)}",
            )

        try:
            filters = self._normalize_contract_filters(dict(request.filters))
        except (TypeError, ValueError) as exc:
            return RetrievalResponse.error(
                query=request.query,
                route=route,
                corpus_version=self.corpus_version,
                error_code="INVALID_FILTER",
                message=str(exc),
            )

        def evidence_factory(
            document: Document,
            score: float,
            score_kind: Optional[str],
        ) -> Evidence:
            try:
                return self._to_evidence(
                    document,
                    score,
                    route,
                    index,
                    score_kind=score_kind,
                )
            except (ContractValidationError, KeyError, TypeError, ValueError) as exc:
                raise InvalidEvidenceMetadataError(str(exc)) from exc

        return self.online_pipeline.execute(
            request,
            route=route,
            index=index,
            corpus_version=self.corpus_version,
            normalized_filters=filters,
            evidence_factory=evidence_factory,
        )

    def _normalize_contract_filters(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Translate transport fields into the unified engine filter syntax."""

        normalized = {
            key: value
            for key, value in filters.items()
            if key not in {"year_from", "year_to"}
        }
        if "year_from" in filters or "year_to" in filters:
            if "year" in normalized:
                raise ValueError("year cannot be combined with year_from/year_to")
            bounds: Dict[str, Any] = {}
            if "year_from" in filters:
                bounds["$gte"] = filters["year_from"]
            if "year_to" in filters:
                bounds["$lte"] = filters["year_to"]
            normalized["year"] = bounds
        return normalized

    def _to_evidence(
        self,
        document: Document,
        score: Any,
        route: IndexType,
        index: Any,
        *,
        score_kind: Optional[str] = None,
    ) -> Evidence:
        metadata = document.metadata
        required = (
            "evidence_id", "paper_id", "title", "chunk_id",
            "pdf_page_start", "pdf_page_end",
        )
        missing = [key for key in required if metadata.get(key) in (None, "")]
        if missing:
            raise ValueError(f"missing required evidence metadata: {missing}")

        authors_value = metadata.get("authors") or ()
        if isinstance(authors_value, str):
            authors = tuple(
                part.strip() for part in re.split(r"\s*;\s*", authors_value)
                if part.strip()
            )
        else:
            authors = tuple(str(author).strip() for author in authors_value if str(author).strip())

        year_value = metadata.get("year")
        year = int(year_value) if year_value not in (None, "") else None
        citation = Citation(
            evidence_id=str(metadata["evidence_id"]),
            paper_id=str(metadata["paper_id"]),
            title=str(metadata["title"]),
            authors=authors,
            year=year,
            doi=metadata.get("doi"),
            pdf_page_start=int(metadata["pdf_page_start"]),
            pdf_page_end=int(metadata["pdf_page_end"]),
            section_title=metadata.get("section_title"),
            chunk_id=str(metadata["chunk_id"]),
            pdf_path=metadata.get("source"),
            pdf_sha256=metadata.get("document_hash"),
        )
        return Evidence(
            content=document.page_content,
            index_type=route,
            citation=citation,
            score=float(score),
            score_kind=score_kind or self._score_kind(index),
            provenance=EvidenceProvenance(
                title_source=str(metadata.get("title_source") or "unknown"),
                authors_source=str(metadata.get("authors_source") or "unknown"),
                doi_source=str(metadata.get("doi_source") or "unknown"),
                section_id=metadata.get("section_id"),
                section_source=metadata.get("section_source"),
                parent_id=metadata.get("parent_id"),
                section_part_index=(
                    int(metadata["section_part_index"])
                    if metadata.get("section_part_index") not in (None, "")
                    else None
                ),
                child_evidence_ids=tuple(metadata.get("child_chunks") or ()),
                is_complete_section=bool(
                    metadata.get("is_complete_section")
                    or metadata.get("retrieved_via_child")
                ),
            ),
        )

    def _score_kind(self, index: Any) -> str:
        explicit = getattr(index, "score_kind", None)
        if explicit:
            return str(explicit)
        strategy = getattr(index, "distance_strategy", None)
        name = getattr(strategy, "name", str(strategy or "")).upper()
        if "EUCLIDEAN" in name:
            return "squared_l2_distance_lower_is_better"
        if "COSINE" in name:
            return "cosine_distance_lower_is_better"
        if "INNER_PRODUCT" in name or "MAX_INNER_PRODUCT" in name:
            return "inner_product_higher_is_better"
        return "faiss_raw_score_semantics_unknown"

    def retrieve(
        self,
        query: str,
        question_type: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        expand_factor: int = 3
    ) -> List[Document]:
        """旧版通用检索入口（仅为兼容保留，请勿用于新的主链路）。

        该接口会在索引缺失或过滤失败时静默降级，无法满足当前专用工具
        合同。新代码应调用 ``SpecializedRetrievalTools``。

        Args:
            query: 用户问题
            question_type: 问题类型（可选，自动推断）
            filters: 元数据过滤条件（可选，自动提取）
            top_k: 返回数量
            expand_factor: 扩展因子（用于过滤后截取）

        Returns:
            检索结果列表
        """
        # 1. 问题路由
        if question_type is None:
            index_name = self.router.route(query)
            logger.debug(f"问题自动路由到: {index_name}")
        else:
            index_name = self.router.get_index_name(question_type)
        logger.debug(f"索引路由: {question_type} -> {index_name}")

        # 2. 元数据过滤
        if filters is None:
            filters = self.filter.extract_from_query(query)
            if filters:
                logger.debug(f"元数据过滤: {filters}")

        # 3. 检查索引是否存在
        if index_name not in self.indices:
            logger.warning(f"索引 {index_name} 不存在，使用段落索引")
            index_name = 'paragraph'

        # 4. 执行检索
        index = self.indices[index_name]
        if index is None:
            logger.error(f"索引 {index_name} 为空")
            return []

        # Metadata is a hard precondition. Never retry without the requested
        # scope, because doing so can return evidence from another paper.
        return index.similarity_search(query, k=top_k, filter=filters)

    def retrieve_with_score(
        self,
        query: str,
        question_type: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """旧版带分数检索入口（仅为兼容保留）。

        新代码应调用 ``SpecializedRetrievalTools``，以获得显式状态和
        结构化错误，而不是静默切换索引或丢弃过滤条件。

        Args:
            query: 用户问题
            question_type: 问题类型
            filters: 元数据过滤条件
            top_k: 返回数量

        Returns:
            结果列表，每个元素包含content、metadata、score
        """
        # 1. 问题路由
        if question_type is None:
            index_name = self.router.route(query)
        else:
            index_name = self.router.get_index_name(question_type)

        # 2. 检查索引
        if index_name not in self.indices or self.indices[index_name] is None:
            logger.warning(f"索引 {index_name} 不存在，使用段落索引")
            index_name = 'paragraph'

        # 3. 执行检索
        index = self.indices[index_name]

        results = index.similarity_search_with_score(query, k=top_k, filter=filters)

        return [
            {
                'content': doc.page_content,
                'metadata': doc.metadata,
                'score': score,
                'chunk_id': doc.metadata.get('chunk_id')
            }
            for doc, score in results
        ]

    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        获取检索统计信息

        Returns:
            统计信息
        """
        stats = {
            'available_indices': list(self.indices.keys()),
            'question_types': list(self.router.QUESTION_TYPE_MAP.keys()),
            'supported_filters': sorted(self.SUPPORTED_FILTERS),
            'filter_timing': 'before_dense_and_full_text_ranking',
            'search_methods': ['full_text', 'embedding'],
            'corpus_version': self.corpus_version,
            'online_pipeline': 'ragflow_online_v1',
            'candidate_pool_size': self.online_pipeline.settings.candidate_pool_size,
            'rerank_candidate_count': self.online_pipeline.settings.rerank_candidate_count,
            'similarity_threshold': self.online_pipeline.settings.similarity_threshold,
            'model_rerank_enabled': self.online_pipeline.settings.model_rerank_enabled,
            'model_reranker_available': self.online_pipeline.reranker is not None,
            'translation_enabled': self.online_pipeline.settings.translation_enabled,
            'keyword_expansion_enabled': self.online_pipeline.settings.keyword_expansion_enabled,
        }
        return stats
