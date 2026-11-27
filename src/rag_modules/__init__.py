"""
BI_Research RAG模块包
包含数据准备、索引构建、检索优化、生成集成四个核心模块
"""

from importlib import import_module


_LAZY_EXPORTS = {
    "DataPreparationModule": (".data_preparation", "DataPreparationModule"),
    "DirectoryPDFLoader": (".data_preparation", "DirectoryPDFLoader"),
    "PDFLoader": (".data_preparation", "PDFLoader"),
    "CoreInfoExtractor": (".data_preparation", "CoreInfoExtractor"),
    "DocumentChunker": (".data_preparation", "DocumentChunker"),
    "CorpusManifest": (".corpus_manifest", "CorpusManifest"),
    "IncrementalCorpusUpdater": (".corpus_manifest", "IncrementalCorpusUpdater"),
    "OfflineIngestionPipeline": (".offline_ingestion", "OfflineIngestionPipeline"),
    "OfflineIngestionResult": (".offline_ingestion", "OfflineIngestionResult"),
    "IndexConstructionModule": (".index_construction", "IndexConstructionModule"),
    "AcademicRetrievalModule": (".retrieval_optimization", "AcademicRetrievalModule"),
    "AcademicQueryRouter": (".retrieval_optimization", "AcademicQueryRouter"),
    "MetadataFilter": (".retrieval_optimization", "MetadataFilter"),
    "GenerationIntegrationModule": (".generation_integration", "GenerationIntegrationModule"),
    "ContextBuilder": (".generation_integration", "ContextBuilder"),
    "PROMPT_TEMPLATES": (".generation_integration", "PROMPT_TEMPLATES"),
}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    # 数据准备模块
    "DataPreparationModule",
    "DirectoryPDFLoader",
    "PDFLoader",
    "CoreInfoExtractor",
    "DocumentChunker",
    "CorpusManifest",
    "IncrementalCorpusUpdater",
    "OfflineIngestionPipeline",
    "OfflineIngestionResult",
    # 索引构建模块
    "IndexConstructionModule",
    # 检索优化模块
    "AcademicRetrievalModule",
    "AcademicQueryRouter",
    "MetadataFilter",
    # 生成集成模块
    "GenerationIntegrationModule",
    "ContextBuilder",
    "PROMPT_TEMPLATES",
]
