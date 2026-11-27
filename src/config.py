"""
BI_Research 配置文件
包含所有模块的配置类
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# =============================================================================
# 数据配置
# =============================================================================

@dataclass
class DataConfig:
    """数据相关配置"""
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("WEB_DATA_DIR", ROOT / "data")).resolve())
    categories: List[str] = field(default_factory=lambda: ["brain_heart_axis"])
    pdf_extension: str = ".pdf"


# =============================================================================
# 分块配置
# =============================================================================

@dataclass
class ChunkingConfig:
    """分块相关配置"""
    paragraph_min_size: int = 100
    paragraph_max_size: int = 500
    section_min_size: int = 500
    section_max_size: int = 2000
    overlap_size: int = 50


# =============================================================================
# 索引配置
# =============================================================================

@dataclass
class IndexConfig:
    """索引相关配置"""
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("WEB_INDEX_DIR", ROOT / "indices")).resolve())
    abstract_index_name: str = "abstract_keywords_index"
    paragraph_index_name: str = "paragraph_index"
    section_index_name: str = "section_index"
    unified_index_name: str = "ragflow_hybrid_index"
    manifest_name: str = "corpus_manifest.json"


# =============================================================================
# Embedding配置
# =============================================================================

@dataclass
class EmbeddingConfig:
    """RAGFlow-aligned, knowledge-base-bound embedding configuration."""
    # Embedding 提供者: "huggingface" (本地)
    provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "huggingface"))
    # The model is bound to the knowledge-base/index identity. Loading a saved
    # index with a different ID, revision, fingerprint or input recipe fails.
    local_model_path: str = field(
        default_factory=lambda: os.getenv(
            "BGE_M3_MODEL_PATH", str(ROOT / "models" / "bge-m3")
        )
    )
    hf_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL_ID", "BAAI/bge-m3"))
    model_revision: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL_REVISION", "5617a9f"))
    embedding_dim: int = 1024
    # 批量编码大小。它只影响资源占用和吞吐，不改变向量语义。
    # 较大的多语言模型可在实验配置中调低，避免 8GB 显存 OOM。
    batch_size: int = 32
    # HuggingFace 设备：默认由 SentenceTransformer 自动选择 CUDA/CPU，
    # 可通过 EMBEDDING_DEVICE=cuda 或 cpu 显式覆盖。
    device: str = field(default_factory=lambda: os.getenv("EMBEDDING_DEVICE", "auto"))
    title_weight: float = 0.1
    vector_weight: float = 0.3
    search_methods: tuple = ("full_text", "embedding")
    candidate_top_k: int = 1024
    num_candidates: int = 2048
    # HuggingFace 镜像（已废弃，保留仅防报错）
    hf_endpoint: Optional[str] = field(default_factory=lambda: os.getenv("HF_ENDPOINT", None))


# =============================================================================
# LLM配置
# =============================================================================

@dataclass
class LLMConfig:
    """LLM相关配置"""
    api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    model_name: str = field(default_factory=lambda: os.getenv("GENERATION_MODEL", "qwen-plus"))
    temperature: float = 0.0
    timeout: int = 120


# =============================================================================
# 生成配置
# =============================================================================

@dataclass
class GenerationConfig:
    """生成相关配置"""
    model_name: str = field(default_factory=lambda: os.getenv("GENERATION_MODEL", "qwen-plus"))
    temperature: float = 0.0
    max_tokens: int = 2048
    default_top_k: int = 5
    max_context_length: int = 20000
    max_context_tokens: int = 12000
    model_context_tokens: int = 32768
    safety_tokens: int = 512
    endpoint: str = field(default_factory=lambda: os.getenv("DASHSCOPE_ENDPOINT", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"))
    timeout_seconds: int = 120
    maximum_requests: int = 120
    maximum_combined_tokens: int = 200000


# =============================================================================
# 检索配置
# =============================================================================

@dataclass
class RetrievalConfig:
    """RAGFlow-shaped online retrieval configuration."""
    default_top_k: int = 5
    candidate_pool_size: int = 64
    rerank_candidate_count: int = 64
    similarity_threshold: float = 0.2
    dense_fallback_threshold: float = 0.17
    allow_dense_fallback: bool = True
    auto_metadata_filter: bool = True
    translation_enabled: bool = field(
        default_factory=lambda: _env_bool("QUERY_TRANSLATION_ENABLED", False)
    )
    translation_target: str = "English"
    keyword_expansion_enabled: bool = field(
        default_factory=lambda: _env_bool("QUERY_KEYWORD_EXPANSION_ENABLED", False)
    )
    keyword_limit: int = 3
    query_transform_model: str = field(
        default_factory=lambda: os.getenv("QUERY_TRANSFORM_MODEL", "qwen-plus")
    )
    reranker_enabled: bool = field(
        default_factory=lambda: _env_bool("RERANKER_ENABLED", True)
    )
    reranker_model_path: str = field(
        default_factory=lambda: os.getenv(
            "RERANKER_MODEL_PATH",
            str(ROOT / "models" / "bge-reranker-v2-m3"),
        )
    )
    reranker_device: str = field(
        default_factory=lambda: os.getenv("RERANKER_DEVICE", "auto")
    )
    reranker_max_length: int = 512
    reranker_batch_size: int = 4
    resolve_parents: bool = True
    deduplicate: bool = True


# =============================================================================
# 统一配置
# =============================================================================

@dataclass
class BIResearchConfig:
    """BI_Research系统配置类"""
    data: DataConfig = field(default_factory=DataConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'data_dir': str(self.data.data_dir),
            'categories': self.data.categories,
            'chunking': {
                'paragraph_min_size': self.chunking.paragraph_min_size,
                'paragraph_max_size': self.chunking.paragraph_max_size,
                'overlap_size': self.chunking.overlap_size,
            },
            'index_dir': str(self.index.index_dir),
            'embedding_provider': self.embedding.provider,
            'embedding_model': self.embedding.hf_model,
            'embedding_dim': self.embedding.embedding_dim,
            'embedding_batch_size': self.embedding.batch_size,
            'embedding_revision': self.embedding.model_revision,
            'embedding_title_weight': self.embedding.title_weight,
            'retrieval_vector_weight': self.embedding.vector_weight,
            'retrieval_search_methods': list(self.embedding.search_methods),
            'retrieval_candidate_pool_size': self.retrieval.candidate_pool_size,
            'retrieval_rerank_candidate_count': self.retrieval.rerank_candidate_count,
            'retrieval_similarity_threshold': self.retrieval.similarity_threshold,
            'retrieval_translation_enabled': self.retrieval.translation_enabled,
            'retrieval_keyword_expansion_enabled': self.retrieval.keyword_expansion_enabled,
            'retrieval_reranker_enabled': self.retrieval.reranker_enabled,
            'llm_model': self.llm.model_name,
            'generation_model': self.generation.model_name,
            'temperature': self.generation.temperature,
            'max_tokens': self.generation.max_tokens,
            'generation_model_context_tokens': self.generation.model_context_tokens,
            'generation_safety_tokens': self.generation.safety_tokens,
            'generation_timeout_seconds': self.generation.timeout_seconds,
        }


# =============================================================================
# 默认配置实例
# =============================================================================

DEFAULT_CONFIG = BIResearchConfig()


def get_config(config_path: Optional[str] = None) -> BIResearchConfig:
    """
    获取配置实例

    Args:
        config_path: 配置文件路径（暂未实现）

    Returns:
        配置实例
    """
    return DEFAULT_CONFIG


def update_config(
    data_dir: Optional[str] = None,
    index_dir: Optional[str] = None,
    embedding_provider: Optional[str] = None,
    embedding_model: Optional[str] = None,
    llm_model: Optional[str] = None,
    generation_model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None
) -> BIResearchConfig:
    """
    更新配置

    Args:
        data_dir: 数据目录
        index_dir: 索引目录
        embedding_provider: Embedding提供者 ("dashscope" / "huggingface")
        embedding_model: Embedding模型名称
        llm_model: LLM模型
        generation_model: 生成模型
        temperature: 温度
        max_tokens: 最大token数

    Returns:
        更新后的配置
    """
    config = DEFAULT_CONFIG

    if data_dir:
        config.data.data_dir = Path(data_dir)

    if index_dir:
        config.index.index_dir = Path(index_dir)

    if embedding_provider:
        config.embedding.provider = embedding_provider

    if embedding_model:
        config.embedding.hf_model = embedding_model

    if llm_model:
        config.llm.model_name = llm_model

    if generation_model:
        config.generation.model_name = generation_model

    if temperature is not None:
        config.generation.temperature = temperature

    if max_tokens is not None:
        config.generation.max_tokens = max_tokens

    return config
