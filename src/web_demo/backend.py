"""Read-only loading and serialized calls through the existing CLI facade.

No ingestion/rebuild is invoked. Only the typed final result's actual Context
is exposed as evidence; retrieval candidates are not relabelled as model Context.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any

from .settings import WebSettings

LOGGER = logging.getLogger(__name__)


class DemoError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 503):
        self.code, self.message, self.status_code = code, message, status_code
        super().__init__(code)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class SourceRegistry:
    """Opaque tokens, never caller-supplied filesystem paths."""
    def __init__(self, corpus: Path):
        self.corpus = corpus.resolve()
        self.records: dict[str, tuple[Path, str]] = {}

    def bind(self, source: dict) -> str | None:
        path = Path(str(source.get('pdf_path') or '')).resolve()
        fingerprint = str(source.get('pdf_sha256') or '')
        if (not path.is_relative_to(self.corpus) or path.is_symlink()
                or path.suffix.lower() != '.pdf' or not path.is_file()
                or not re.fullmatch(r'[a-fA-F0-9]{64}', fingerprint)):
            return None
        token = hashlib.sha256((str(path) + '\0' + fingerprint).encode()).hexdigest()
        self.records[token] = (path, fingerprint.lower())
        return '/api/documents/' + token

    def resolve(self, token: str) -> Path:
        record = self.records.get(token)
        if record is None:
            raise DemoError('document_not_found', '此来源暂不可打开，请重新提问获取来源。', 404)
        path, expected = record
        if (not path.resolve().is_relative_to(self.corpus) or path.is_symlink()
                or not path.is_file() or file_sha(path) != expected):
            raise DemoError('document_changed', '原文件已变化，本次不能定位到相同证据。', 409)
        return path


class ObservedTools:
    """Observe the existing search response without changing routing or ranking."""
    def __init__(self, delegate: Any, path_map: dict[str, str] | None = None):
        self.delegate, self.last = delegate, None
        self.path_map = path_map or {}

    def _call(self, name: str, request: Any):
        self.last = getattr(self.delegate, name)(request)
        if self.path_map and self.last.results:
            # Transport-only path relocation, e.g. a Windows-built index mounted
            # in a Linux container. Keep content, IDs, scores and order unchanged.
            hits = tuple(replace(hit, pdf_path=self.path_map[hit.pdf_path])
                         if hit.pdf_path in self.path_map else hit for hit in self.last.results)
            self.last = replace(self.last, results=hits)
        return self.last

    def search_papers(self, request):
        return self._call('search_papers', request)

    def search_section_passages(self, request):
        return self._call('search_section_passages', request)

    def search_evidence_passages(self, request):
        return self._call('search_evidence_passages', request)


class FrozenRAGBackend:
    def __init__(self, settings: WebSettings):
        self.settings = settings
        self.loaded = False
        self.system = None
        self.observer = None
        self.registry = SourceRegistry(settings.data_dir)
        self.paper_count = None

    def info(self) -> dict:
        # No model import, load, provider call or data write on GET /api/info.
        from src.config import BIResearchConfig
        config = BIResearchConfig()
        manifest_path = self.settings.index_dir / config.index.unified_index_name / 'manifest.json'
        count = None
        try:
            count = json.loads(manifest_path.read_text(encoding='utf-8')).get('document_count')
        except (OSError, ValueError):
            pass
        return {
            'loaded': self.loaded, 'index_available': manifest_path.is_file(),
            'snapshot': self.settings.snapshot_name, 'paper_count': self.paper_count,
            'chunk_count': count if isinstance(count, int) else None,
            'embedding_model': config.embedding.hf_model,
            'generation_model': config.generation.model_name,
            'api_key_configured': bool(os.getenv('DASHSCOPE_API_KEY', '').strip()),
        }

    def load(self) -> None:
        if self.loaded:
            return
        # Local models must already exist; this adapter never downloads them.
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        from src.config import BIResearchConfig
        from src.main import BIResearchRAGSystem
        from src.rag_modules.index_construction import IndexConstructionModule
        from src.rag_modules.retrieval_optimization import AcademicRetrievalModule
        from src.retrieval_tools import SpecializedRetrievalTools
        from .diagnostics import DiagnosticGenerationModule

        config = BIResearchConfig()
        config.data.data_dir = self.settings.data_dir
        config.index.index_dir = self.settings.index_dir
        location = config.index.index_dir / config.index.unified_index_name
        if not (location / 'manifest.json').is_file():
            raise DemoError('index_missing', '找不到当前格式的统一索引。请按运行说明设置 WEB_INDEX_DIR；网页不会自动重建旧索引。')
        index = IndexConstructionModule(embedding_config=config.embedding, index_config=config.index)
        manifest = json.loads((location / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('engine_signature') != index.engine_spec.signature:
            raise DemoError('index_incompatible', '索引与当前模型/配置身份不一致，已停止加载；不会回退到旧模型。')
        indices = load_index_readonly(index, location)
        if not indices:
            raise DemoError('index_invalid', '统一索引未通过完整性检查，请检查已有索引和本地模型。')
        system = BIResearchRAGSystem(config)
        system.index_module, system.indices = index, indices
        system.retrieval_module = AcademicRetrievalModule(
            indices=indices, embeddings=index.embedding_model, config=config,
            corpus_version='readonly-' + str(manifest.get('documents_sha256', 'unknown'))[:24],
        )
        path_map = {}
        for doc in index._engine._documents.values():
            relative = Path(str(doc.metadata.get('corpus_relative_path') or '').replace('\\', '/'))
            candidate = (self.settings.data_dir / relative).resolve()
            original = str(doc.metadata.get('source') or '')
            if (original and not relative.is_absolute() and '..' not in relative.parts
                    and candidate.is_relative_to(self.settings.data_dir.resolve())
                    and candidate.is_file() and candidate.suffix.lower() == '.pdf'):
                path_map[original] = str(candidate)
        self.observer = ObservedTools(SpecializedRetrievalTools(system.retrieval_module), path_map)
        system.retrieval_tools = self.observer
        options = config.generation
        system.generation_module = DiagnosticGenerationModule(
            model_name=options.model_name, temperature=options.temperature,
            max_tokens=options.max_tokens, max_context_tokens=options.max_context_tokens,
            max_context_characters=options.max_context_length,
            model_context_tokens=options.model_context_tokens, safety_tokens=options.safety_tokens,
            timeout_seconds=options.timeout_seconds, endpoint=options.endpoint,
            maximum_requests=options.maximum_requests,
            maximum_combined_tokens=options.maximum_combined_tokens,
        )
        system.generation_module.set_citation_embeddings(index.embedding_model)
        self.paper_count = len({str(doc.metadata.get('paper_id') or '')
                               for doc in index._engine._documents.values()} - {''})
        self.system, self.loaded = system, True

    def ask(self, question: str) -> dict:
        if not os.getenv('DASHSCOPE_API_KEY', '').strip():
            raise DemoError('key_missing', '服务端未配置百炼 API Key。请在私有 .env 中配置，不要在网页输入密钥。')
        self.load()
        generation = self.system.generation_module
        # last_* are mutable compatibility fields. Clear them under the service
        # lock so no-hit/errors cannot inherit a previous question's sources.
        generation.last_generation_result = None
        generation.last_context_result = None
        self.observer.last = None
        answer = self.system.ask(question, stream=False)
        result = generation.last_generation_result
        if result is None:
            response = self.observer.last
            status = getattr(getattr(response, 'status', None), 'value', '')
            if status == 'no_hits':
                return {'status': 'no_evidence', 'answer': str(answer), 'sources': [], 'trace': {}}
            raise DemoError('retrieval_unavailable', '本次检索没有正常完成，请检查本地索引和模型。')
        return self._present(result.to_dict())

    def _present(self, result: dict) -> dict:
        cited = {str(item.get('source_id')) for item in result.get('references', [])}
        quotes = {str(item.get('source_id')): item.get('quote') for item in result.get('references', [])}
        sources = []
        for item in result.get('evidence_references', []):
            source_id = str(item.get('source_id', ''))
            if not re.fullmatch(r'E\d{1,6}', source_id):
                continue
            pages = item.get('pdf_pages') or []
            valid_pages = [int(page) for page in pages if isinstance(page, int) and not isinstance(page, bool) and page >= 1]
            sources.append({
                'source_id': source_id, 'title': str(item.get('title') or '未提供标题'),
                'pages': valid_pages, 'content': str(item.get('content') or ''),
                'quote': str(quotes.get(source_id) or ''), 'cited': source_id in cited,
                'document_url': self.registry.bind(item),
            })
        trace = result.get('trace') or {}
        return {
            'status': str(result.get('status') or 'invalid_response'),
            'answer': str(result.get('answer') or ''), 'sources': sources,
            'trace': {key: trace.get(key) for key in ('status', 'latency_ms', 'question_type', 'model')},
            'citation_resolved': bool(result.get('citation_resolved')),
            'semantic_support': str(result.get('semantic_support') or 'unreviewed'),
        }

    def document(self, token: str) -> Path:
        return self.registry.resolve(token)


class DemoService:
    """One local user, one in-flight operation; no queue or cross-request races."""
    def __init__(self, backend: Any):
        self.backend = backend
        self.lock = threading.Lock()

    def info(self) -> dict:
        return {**self.backend.info(), 'busy': self.lock.locked()}

    def run(self, operation: str, *args):
        if not self.lock.acquire(blocking=False):
            raise DemoError('busy', '上一项操作仍在进行，请等待完成；本次没有新增模型请求。', 409)
        try:
            if operation == 'load':
                self.backend.load()
                return self.backend.info()
            return self.backend.ask(*args)
        except DemoError:
            raise
        except Exception as exc:
            LOGGER.warning('Local demo operation failed: %s (%s)', operation, type(exc).__name__)
            raise DemoError('operation_failed', '操作未完成。请检查本地模型、索引和服务端配置；不会自动重试。') from None
        finally:
            self.lock.release()


def load_index_readonly(index: Any, location: Path) -> dict:
    """Same snapshot checks, without the core loader's repair/rename fallback.

    The public core load_index can recover a last-good directory by writing it
    back. A demo's read-only mount must fail instead of attempting that repair.
    """
    from src.rag_modules.ragflow_search_engine import RAGFlowSearchEngine
    engine = RAGFlowSearchEngine._load_local_directory(location, index.embedding_model, index.engine_spec)
    index._engine = engine
    types = sorted({value for doc in engine._documents.values() for value in doc.metadata.get('index_types', [])})
    index._indices = {name: engine.view(name) for name in types}
    index._rebuild_chunk_mappings()
    return index._indices
