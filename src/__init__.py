"""
BI_Research RAG系统包
"""

from importlib import import_module

from .config import (
    BIResearchConfig,
    DataConfig,
    ChunkingConfig,
    IndexConfig,
    EmbeddingConfig,
    LLMConfig,
    GenerationConfig,
    RetrievalConfig,
    DEFAULT_CONFIG,
    get_config,
    update_config,
)


# Keep the package import lightweight.  Importing ``src.rag_contracts`` must not
# require PDF, vector database, embedding, or LLM dependencies.  Existing
# ``from src import PDFLoader`` style imports remain supported through lazy
# attribute loading.
_LAZY_EXPORTS = {
    "DataPreparationModule": (".rag_modules.data_preparation", "DataPreparationModule"),
    "DirectoryPDFLoader": (".rag_modules.data_preparation", "DirectoryPDFLoader"),
    "PDFLoader": (".rag_modules.data_preparation", "PDFLoader"),
    "CoreInfoExtractor": (".rag_modules.data_preparation", "CoreInfoExtractor"),
    "DocumentChunker": (".rag_modules.data_preparation", "DocumentChunker"),
    "IndexConstructionModule": (".rag_modules.index_construction", "IndexConstructionModule"),
    "AcademicRetrievalModule": (".rag_modules.retrieval_optimization", "AcademicRetrievalModule"),
    "AcademicQueryRouter": (".rag_modules.retrieval_optimization", "AcademicQueryRouter"),
    "MetadataFilter": (".rag_modules.retrieval_optimization", "MetadataFilter"),
    "GenerationIntegrationModule": (".rag_modules.generation_integration", "GenerationIntegrationModule"),
    "ContextBuilder": (".rag_modules.generation_integration", "ContextBuilder"),
    "PROMPT_TEMPLATES": (".rag_modules.generation_integration", "PROMPT_TEMPLATES"),
    "SpecializedRetrievalTools": (".retrieval_tools", "SpecializedRetrievalTools"),
    "RetrievalIntentClassifier": (".retrieval_tools", "RetrievalIntentClassifier"),
    "PaperSearchRequest": (".retrieval_tools", "PaperSearchRequest"),
    "EvidenceSearchRequest": (".retrieval_tools", "EvidenceSearchRequest"),
    "SectionSearchRequest": (".retrieval_tools", "SectionSearchRequest"),
}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    # 配置模块
    "BIResearchConfig",
    "DataConfig",
    "ChunkingConfig",
    "IndexConfig",
    "EmbeddingConfig",
    "LLMConfig",
    "GenerationConfig",
    "RetrievalConfig",
    "DEFAULT_CONFIG",
    "get_config",
    "update_config",
    # RAG模块
    "DataPreparationModule",
    "DirectoryPDFLoader",
    "PDFLoader",
    "CoreInfoExtractor",
    "DocumentChunker",
    "IndexConstructionModule",
    "AcademicRetrievalModule",
    "AcademicQueryRouter",
    "MetadataFilter",
    "GenerationIntegrationModule",
    "ContextBuilder",
    "PROMPT_TEMPLATES",
    "SpecializedRetrievalTools",
    "RetrievalIntentClassifier",
    "PaperSearchRequest",
    "EvidenceSearchRequest",
    "SectionSearchRequest",
]
