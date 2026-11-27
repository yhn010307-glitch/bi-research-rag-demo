"""
BI_Research 生成集成模块
负责LLM集成、7类回答任务、RAGFlow标准知识块组装和双模式输出

架构决策参考:
- Enhanced Card: BI_Research生成集成模块架构决策.md
- G1: 阿里云百炼平台 (qwen/deepseek)
- G2: 7类专属提示词模板
- G3: 正式链路按检索顺序组装完整知识块；旧自适应构建器仅供历史回放
- G4: 双模式输出 (流式/非流式)
- G5: 复用检索模块的question_type
- G6: RAG三元组评估
"""

import logging
from dataclasses import dataclass
import hashlib
import re
from typing import Dict, List, Mapping, Optional, Any, Generator, Sequence, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# =============================================================================
# 7类问题专属提示词模板
# =============================================================================

PROMPT_TEMPLATES = {
    '概念解释': """你是一位专业的学术助手。请根据以下文献信息回答用户的问题。

用户问题: {question}

相关文献信息:
{context}

请按以下格式回答：
## 定义
[给出精确的概念定义]

## 来源
[引用相关文献，标注文献来源]

## 相关说明
[补充相关知识点]

注意：回答必须基于提供的文献信息，不要添加未提及的内容。引用时请标注文献来源。""",

    '文献推荐': """你是一位专业的学术助手。请根据以下文献信息为用户推荐相关论文。

用户问题: {question}

相关文献列表:
{context}

请按以下格式推荐：
## 推荐论文

1. [论文标题及年份来源已标注在上方]
   - 核心贡献：[一句话概括主要贡献]
   - 适用场景：[为什么推荐这篇]

2. ...

注意：只推荐文献中确实存在的论文，不要虚构。""",

    '热点探测': """你是一位专业的学术助手。请根据以下文献分析领域研究热点和趋势。

用户问题: {question}

文献汇总:
{context}

请按以下格式分析：
## 研究热点

### 热点1: [主题名称]
- 相关论文数量：[X篇]
- 主要方法/技术：[概括]
- 代表性成果：[简述]
- 发展趋势：[分析]

### 热点2: ...

## 趋势预测
[对未来研究方向的分析]

## 数据来源
[标注统计了哪些文献]

注意：分析必须基于提供的文献，不要添加未提及的内容。""",

    '技术细节': """你是一位专业的学术助手。请根据以下文献详细回答用户关于技术方法的问题。

用户问题: {question}

技术相关文献:
{context}

请按以下格式详细回答：
## 技术方法
[详细描述方法]

## 实现步骤
[如果适用，列出步骤]

## 实验结果
[引用文献中的实验结果，标注来源]

## 引用来源
[标注相关文献]

注意：回答必须基于提供的文献信息，详细且准确。引用时请标注文献来源。""",

    '技术总结': """你是一位专业的学术助手。请根据以下文献总结相关技术方法。

用户问题: {question}

文献汇总:
{context}

请按以下格式总结：
## 技术方法总结

### 方法1: [方法名称]
- 原理：[简要说明]
- 优点：[概括]
- 缺点/局限：[概括]

### 方法2: ...

## 方法对比
[对比各方法的适用场景]

## 文献来源
[列出参考的文献]

注意：总结必须基于提供的文献，分类清晰，客观准确。""",

    '通用问答': """你是一位专业的学术助手。请根据以下文献综合回答用户的问题。

用户问题: {question}

相关文献:
{context}

请按以下格式回答：
## 综合回答
[综合多篇文献给出完整回答]

## 文献支持
- [文献1]: [相关段落摘要，标注来源]
- [文献2]: ...

注意：综合多篇文献的观点，标注每条信息的来源。""",

    '文章理解': """你是一位专业的学术助手。请根据以下文献总结论文的主要内容和贡献。

用户问题: {question}

论文内容:
{context}

请按以下格式总结：
## 主要贡献

### 贡献1: [具体贡献描述]
### 贡献2: ...

## 创新点
[论文的主要创新]

## 方法概述
[简述采用的方法]

## 实验结果
[简述主要实验结果]

## 局限性
[论文的不足或待改进之处]

## 引用来源
[标注文献]

注意：总结必须基于提供的论文内容，客观准确，标注来源。"""
}


# =============================================================================
# 上下文构建器
# =============================================================================

@dataclass(frozen=True)
class ContextBuildResult:
    text: str
    included_evidence_ids: Tuple[str, ...]
    dropped_evidence_ids: Tuple[str, ...]
    token_count: int
    character_count: int
    duplicate_count: int


class ContextBuilder:
    """Historical question-type Context builder, retained for frozen replays.

    The formal generator uses StandardRAGContextBuilder below instead.
    """

    # 各类问题的上下文策略配置
    CONTEXT_STRATEGY: Dict[str, Dict[str, Any]] = {
        '概念解释': {
            'priority_layers': ['abstract_keywords', 'paragraph'],
            'abstract_ratio': 0.6,
            'chunk_limit': 300,
            'max_total': 2000,
            'max_tokens': 1000,
        },
        '文献推荐': {
            'priority_layers': ['abstract_keywords'],
            'abstract_ratio': 1.0,
            'chunk_limit': 400,
            'max_total': 2500,
            'max_tokens': 1200,
        },
        '热点探测': {
            'priority_layers': ['abstract_keywords'],
            'abstract_ratio': 1.0,
            'chunk_limit': 500,
            'max_total': 4000,
            'max_tokens': 1800,
        },
        '技术细节': {
            'priority_layers': ['paragraph', 'section'],
            'abstract_ratio': 0.2,
            'chunk_limit': 400,
            'max_total': 2000,
            'max_tokens': 1000,
        },
        '技术总结': {
            'priority_layers': ['abstract_keywords', 'paragraph'],
            'abstract_ratio': 0.4,
            'chunk_limit': 300,
            'max_total': 2500,
            'max_tokens': 1200,
        },
        '通用问答': {
            'priority_layers': ['paragraph', 'abstract_keywords'],
            'abstract_ratio': 0.3,
            'chunk_limit': 300,
            'max_total': 2000,
            'max_tokens': 1000,
        },
        '文章理解': {
            'priority_layers': ['section', 'paragraph'],
            'abstract_ratio': 0.1,
            'chunk_limit': 500,
            'max_total': 2500,
            'max_tokens': 1200,
        },
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        *,
        max_context_tokens: Optional[int] = None,
        max_context_characters: Optional[int] = None,
    ):
        """
        初始化上下文构建器

        Args:
            config: 自定义策略配置
        """
        self.config = config or {}
        self.max_context_tokens = max_context_tokens
        self.max_context_characters = max_context_characters
        self._encoding = None

    def build_context(
        self,
        docs: List[Document],
        question_type: str,
        query: str
    ) -> str:
        """
        构建上下文

        Args:
            docs: 检索到的文档列表
            question_type: 问题类型
            query: 用户问题

        Returns:
            格式化的上下文字符串
        """
        return self.build_context_result(docs, question_type, query).text

    def build_context_result(
        self,
        docs: List[Document],
        question_type: str,
        query: str,
    ) -> ContextBuildResult:
        if not docs:
            empty = "暂无相关文献信息。"
            return ContextBuildResult(empty, (), (), self._token_count(empty), len(empty), 0)

        # 获取策略
        strategy = self.CONTEXT_STRATEGY.get(
            question_type,
            self.CONTEXT_STRATEGY.get('通用问答')
        )

        unique_docs, duplicate_count = self._deduplicate(docs)
        by_layer = self._group_by_layer(unique_docs)
        priority = list(strategy.get('priority_layers') or [])
        for layer in ('abstract_keywords', 'paragraph', 'section'):
            if layer not in priority:
                priority.append(layer)
        ordered = [doc for layer in priority for doc in by_layer.get(layer, [])]

        max_tokens = int(self.max_context_tokens or strategy.get('max_tokens', 1200))
        max_characters = int(self.max_context_characters or strategy['max_total'])
        # Offline chunks are already bounded in token space.  Keep the same
        # unit here so Chinese evidence is not truncated far more aggressively
        # than English evidence merely because it uses fewer whitespace
        # separated words.
        chunk_tokens = int(strategy['chunk_limit'])
        context_parts: List[str] = []
        included: List[str] = []
        dropped: List[str] = []

        for doc in ordered:
            evidence_id = self._evidence_id(doc)
            doc_text = self._format_document(doc)
            doc_text = self._truncate_tokens(doc_text, chunk_tokens)
            remaining_tokens = max_tokens - self._token_count("\n\n---\n\n".join(context_parts))
            remaining_characters = max_characters - len("\n\n---\n\n".join(context_parts))
            if remaining_tokens <= 0 or remaining_characters <= 0:
                dropped.append(evidence_id)
                continue
            doc_text = self._truncate_tokens(doc_text, remaining_tokens)
            doc_text = self._truncate_characters(doc_text, remaining_characters)
            if not doc_text.strip():
                dropped.append(evidence_id)
                continue
            context_parts.append(doc_text)
            included.append(evidence_id)

        text = "\n\n---\n\n".join(context_parts) or "暂无相关文献信息。"
        return ContextBuildResult(
            text=text,
            included_evidence_ids=tuple(included),
            dropped_evidence_ids=tuple(dropped),
            token_count=self._token_count(text),
            character_count=len(text),
            duplicate_count=duplicate_count,
        )

    def _group_by_layer(self, docs: List[Document]) -> Dict[str, List[Document]]:
        """按chunk类型分组"""
        by_layer = {
            'abstract_keywords': [],
            'paragraph': [],
            'section': [],
        }

        for doc in docs:
            chunk_type = doc.metadata.get('chunk_type', 'paragraph')
            if chunk_type in by_layer:
                by_layer[chunk_type].append(doc)
            else:
                by_layer['paragraph'].append(doc)

        return by_layer

    def _format_document(self, doc: Document) -> str:
        """Format every layer through one provenance-complete source contract."""
        metadata = doc.metadata
        title = metadata.get('title') or metadata.get('parent_paper') or '未知论文'
        year = metadata.get('year', '未知年份')
        evidence_id = self._evidence_id(doc)
        section = metadata.get('section_title') or '未标注章节'
        page_start = metadata.get('pdf_page_start')
        page_end = metadata.get('pdf_page_end')
        pages = '未知'
        if page_start not in (None, ''):
            pages = str(page_start) if page_end in (None, '', page_start) else f"{page_start}-{page_end}"
        completeness = ''
        if metadata.get('chunk_type') == 'section' and metadata.get('is_complete_section') is False:
            completeness = '；当前为章节片段'
        return (
            f"[{evidence_id}] {title} ({year})；章节：{section}；PDF页：{pages}{completeness}\n"
            f"{doc.page_content.strip()}"
        )

    @staticmethod
    def _evidence_id(doc: Document) -> str:
        return str(doc.metadata.get('evidence_id') or doc.metadata.get('chunk_id') or 'unknown-evidence')

    def _deduplicate(self, docs: Sequence[Document]) -> Tuple[List[Document], int]:
        seen = set()
        result: List[Document] = []
        for doc in docs:
            paper_id = str(doc.metadata.get('paper_id') or '')
            evidence_id = self._evidence_id(doc)
            body_hash = hashlib.sha256(
                " ".join(doc.page_content.split()).casefold().encode('utf-8')
            ).hexdigest()
            keys = ((paper_id, evidence_id), (paper_id, body_hash))
            if any(key in seen for key in keys):
                continue
            seen.update(keys)
            result.append(doc)
        return result, len(docs) - len(result)

    def _token_count(self, text: str) -> int:
        try:
            if self._encoding is None:
                import tiktoken

                self._encoding = tiktoken.get_encoding('cl100k_base')
            return len(self._encoding.encode(text))
        except Exception:
            return len(re.findall(r"[A-Za-z0-9_]+|[^\s]", text))

    def _truncate_tokens(self, text: str, limit: int) -> str:
        if self._token_count(text) <= limit:
            return text
        try:
            if self._encoding is None:
                import tiktoken

                self._encoding = tiktoken.get_encoding('cl100k_base')
            suffix = " …[截断]"
            suffix_tokens = self._encoding.encode(suffix)
            body = self._encoding.encode(text)[: max(0, limit - len(suffix_tokens))]
            return self._encoding.decode(body).rstrip() + suffix
        except Exception:
            return self._truncate_characters(text, max(1, limit * 2))

    @staticmethod
    def _truncate_characters(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        suffix = " …[截断]"
        return text[: max(0, limit - len(suffix))].rstrip() + suffix


# =============================================================================
# 生成集成模块
# =============================================================================

class StandardRAGContextBuilder(ContextBuilder):
    """Local port of pinned RAGFlow chat_pipeline.go::kbPrompt (2451).

    Keep retrieval order and complete bodies. Its first pass counts BODY
    tokens, admits the crossing chunk, then stops once 97% is exceeded.
    Whole-request fitting remains the generation pipeline's responsibility.
    No question-type ordering, short per-chunk preview or character clipping
    participates in this standard path. Source IDs/metadata adapt our existing
    citation registry; no service or model is invoked here.
    """

    @staticmethod
    def format_source_block(source_id: str, metadata: Mapping[str, Any], body: str) -> str:
        lines = [f"\nID: {source_id}"]
        if metadata.get("title"):
            lines.append(f"├── Title: {metadata['title']}")
        for key in ("year", "doi", "pdf_pages", "evidence_id"):
            value = metadata.get(key)
            if value not in (None, "", []):
                lines.append(f"├── {key}: {value}")
        lines.append("└── Content:\n" + body)
        return "\n".join(lines)

    def build_context_result(
        self, docs: List[Document], question_type: str, query: str,
    ) -> ContextBuildResult:
        # kbPrompt does not branch on question type or rewrite the question.
        del question_type, query
        nonempty = [doc for doc in docs if doc.page_content]
        max_tokens = int(self.max_context_tokens or 32768)
        used = 0
        selected: List[Document] = []
        for doc in nonempty:
            used += self._token_count(doc.page_content)
            selected.append(doc)
            if max_tokens * 0.97 < used:
                break
        blocks: List[str] = []
        for index, doc in enumerate(selected, 1):
            metadata = {
                "title": doc.metadata.get("title") or doc.metadata.get("parent_paper"),
                "year": doc.metadata.get("year"), "doi": doc.metadata.get("doi"),
                "pdf_pages": [doc.metadata.get("pdf_page_start"), doc.metadata.get("pdf_page_end")],
                "evidence_id": self._evidence_id(doc),
            }
            blocks.append(self.format_source_block(f"E{index:02d}", metadata, doc.page_content))
        text = "\n\n------\n\n".join(blocks)
        included = tuple(self._evidence_id(doc) for doc in selected)
        # No content deduplication is added here: upstream retrieval owns it.
        dropped = tuple(self._evidence_id(doc) for doc in nonempty[len(selected):])
        return ContextBuildResult(text, included, dropped, self._token_count(text), len(text), 0)


class GenerationIntegrationModule:
    """
    生成集成模块 - 负责LLM集成和回答生成

    架构决策:
    - G1: 阿里云百炼平台 (qwen/deepseek)
    - G2: 7类专属提示词模板
    - G3: 按问题类型自适应上下文构建
    - G4: 双模式输出 (流式/非流式)
    - G5: 复用检索模块的question_type
    """

    def __init__(
        self,
        model_name: str = "qwen3.8-max-0902",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        api_key: Optional[str] = None,
        max_context_tokens: int = 1200,
        max_context_characters: int = 20000,
        model_context_tokens: int = 32768,
        safety_tokens: int = 512,
        timeout_seconds: int = 120,
        endpoint: str = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        maximum_requests: int = 120,
        maximum_combined_tokens: int = 200000,
        provider: Any = None,
        citation_embeddings: Any = None,
    ):
        """Create the generation facade; provider construction remains lazy."""
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.model_context_tokens = model_context_tokens
        self.safety_tokens = safety_tokens
        self.timeout_seconds = timeout_seconds
        self.endpoint = endpoint
        self.maximum_requests = maximum_requests
        self.maximum_combined_tokens = maximum_combined_tokens
        self._provider = provider
        self._citation_embeddings = citation_embeddings
        self._pipeline = None
        self.context_builder = StandardRAGContextBuilder(
            max_context_tokens=max_context_tokens,
            max_context_characters=max_context_characters,
        )
        self.last_context_result: Optional[ContextBuildResult] = None
        self.last_generation_result: Any = None

        logger.info(f"生成模块初始化完成，模型: {self.model_name}")

    def _get_pipeline(self):
        if self._pipeline is None:
            # Local import avoids a module cycle: citation_binding deliberately
            # reuses ContextBuilder from this file.
            from .generation_pipeline import AliyunOpenAIProvider, GenerationPipeline

            if self._provider is None:
                self._provider = AliyunOpenAIProvider(
                    model_name=self.model_name,
                    api_key=self.api_key,
                    endpoint=self.endpoint,
                    temperature=self.temperature,
                    timeout_seconds=self.timeout_seconds,
                    maximum_requests=self.maximum_requests,
                    maximum_combined_tokens=self.maximum_combined_tokens,
                )
            self._pipeline = GenerationPipeline(
                self._provider,
                citation_embeddings=self._citation_embeddings,
                model_context_tokens=self.model_context_tokens,
                max_completion_tokens=self.max_tokens,
                safety_tokens=self.safety_tokens,
                max_context_characters=self.context_builder.max_context_characters or 20000,
            )
        return self._pipeline

    def set_citation_embeddings(self, embeddings: Any) -> None:
        """Reuse the loaded KB embedder for RAGFlow-style answer citations."""
        if embeddings is self._citation_embeddings:
            return
        self._citation_embeddings = embeddings
        # Recreate lazily so the finalizer and its vector cache use one model.
        self._pipeline = None

    def generate_result(
        self,
        query: str,
        docs: List[Document],
        question_type: str = "通用问答",
        *,
        request_id: Optional[str] = None,
        history: Sequence[Tuple[str, str]] = (),
    ):
        """Return the authoritative typed result used by every public mode."""
        from .generation_pipeline import GenerationRequest

        request = GenerationRequest(
            query=query,
            documents=tuple(docs),
            question_type=question_type,
            history=tuple(history),
            request_id=request_id,
        )
        pipeline = self._get_pipeline()
        self.last_generation_result = pipeline.generate(request)
        # This is the actual prepared model Context, not a separately clipped
        # preview that can disagree with the evidence the model saw.
        self.last_context_result = pipeline.last_context_result
        return self.last_generation_result

    def generate(
        self,
        query: str,
        docs: List[Document],
        question_type: str = "通用问答",
        stream: bool = False
    ) -> Any:
        """
        生成回答

        Args:
            query: 用户问题
            docs: 检索到的文档列表
            question_type: 问题类型（7类之一）
            stream: 是否流式输出

        Returns:
            生成的回答或生成器
        """
        # Never expose unverified streaming fragments. Both public modes use
        # the same finalizer and stream mode yields only the validated answer.
        result = self.generate_result(query, docs, question_type)
        if stream:
            def validated_stream():
                yield result.answer
            return validated_stream()
        return result.answer

    def generate_concept(self, query: str, docs: List[Document], stream: bool = False) -> Any:
        """概念解释类问题生成"""
        return self.generate(query, docs, '概念解释', stream)

    def generate_recommendation(self, query: str, docs: List[Document], stream: bool = False) -> Any:
        """文献推荐类问题生成"""
        return self.generate(query, docs, '文献推荐', stream)

    def generate_hotspot(self, query: str, docs: List[Document], stream: bool = False) -> Any:
        """热点探测类问题生成"""
        return self.generate(query, docs, '热点探测', stream)

    def generate_technical_detail(self, query: str, docs: List[Document], stream: bool = False) -> Any:
        """技术细节类问题生成"""
        return self.generate(query, docs, '技术细节', stream)

    def generate_technical_summary(self, query: str, docs: List[Document], stream: bool = False) -> Any:
        """技术总结类问题生成"""
        return self.generate(query, docs, '技术总结', stream)

    def generate_general_qa(self, query: str, docs: List[Document], stream: bool = False) -> Any:
        """通用问答类问题生成"""
        return self.generate(query, docs, '通用问答', stream)

    def generate_paper_understanding(self, query: str, docs: List[Document], stream: bool = False) -> Any:
        """文章理解类问题生成"""
        return self.generate(query, docs, '文章理解', stream)

    def get_supported_question_types(self) -> List[str]:
        """获取支持的问题类型"""
        return list(PROMPT_TEMPLATES.keys())

    def get_prompt_template(self, question_type: str) -> str:
        """获取指定问题类型的模板"""
        return PROMPT_TEMPLATES.get(question_type, PROMPT_TEMPLATES['通用问答'])


# =============================================================================
# 便捷函数
# =============================================================================

def create_generation_module(
    model_name: str = "qwen3.8-max-0902",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    api_key: Optional[str] = None
) -> GenerationIntegrationModule:
    """
    创建生成模块实例

    Args:
        model_name: 模型名称
        temperature: 温度
        max_tokens: 最大token数
        api_key: API密钥

    Returns:
        GenerationIntegrationModule实例
    """
    return GenerationIntegrationModule(
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key
    )
