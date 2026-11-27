"""Error-only, allowlisted local diagnostics; never store model input/output."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re

from .settings import ROOT
from src.rag_modules.generation_integration import GenerationIntegrationModule
from src.rag_modules.generation_pipeline import AliyunOpenAIProvider, ProviderCallError

LOGGER = logging.getLogger(__name__)
ERROR_LOG = ROOT / 'logs' / 'web_provider_errors.jsonl'


def safe_code(value, secret: str) -> str:
    """No free-form server messages, URLs, credentials or request bodies."""
    text = str(value or '')
    if (secret and secret in text) or re.search(r'(?i)(sk-|bearer|authorization)', text):
        return 'REDACTED'
    return text if re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{0,79}', text) else 'OTHER'


class DiagnosticProvider(AliyunOpenAIProvider):
    """Same provider, payload, budgets and stop-on-failure; observe errors only."""
    error_log: Path = ERROR_LOG

    def _write_call(self, record):
        if record.get('status') == 'completed':
            return
        event = {
            'time_utc': datetime.now(timezone.utc).isoformat(),
            'status': safe_code(record.get('status'), self.api_key),
        }
        for name in ('attempt', 'http_status'):
            if type(record.get(name)) is int:
                event[name] = record[name]
        if record.get('error_type'):
            event['error_type'] = safe_code(record['error_type'], self.api_key)
        error = record.get('provider_error')
        if isinstance(error, dict):
            for name in ('code', 'type'):
                if name in error:
                    event['provider_' + name] = safe_code(error[name], self.api_key)
        if record.get('error_code'):
            event['error_code'] = safe_code(record['error_code'], self.api_key)
        http = event.get('http_status')
        event['category'] = {
            401: 'authentication', 403: 'permission', 404: 'endpoint_or_model',
            429: 'quota_or_rate_limit',
        }.get(http, 'server_error' if isinstance(http, int) and http >= 500 else 'see_status_and_code')
        try:
            self.error_log.parent.mkdir(parents=True, exist_ok=True)
            with self.error_log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=True) + '\n')
        except OSError:
            # A diagnostics disk failure must neither retry nor replace the
            # original model outcome; stderr itself is captured by the service.
            LOGGER.warning('Provider diagnostics file unavailable; event=%s', json.dumps(event))

    def invoke(self, messages, *, max_completion_tokens):
        try:
            return super().invoke(messages, max_completion_tokens=max_completion_tokens)
        except ProviderCallError as exc:
            # Also covers local STOPPED/REQUEST_CAP/TOKEN_CAP (no HTTP request).
            self._write_call({'status': 'provider_failure', 'error_code': exc.code})
            raise


class DiagnosticGenerationModule(GenerationIntegrationModule):
    """Keep construction lazy, including a knowledge-base load without a Key."""
    def _get_pipeline(self):
        if self._provider is None:
            self._provider = DiagnosticProvider(
                model_name=self.model_name, api_key=self.api_key,
                endpoint=self.endpoint, temperature=self.temperature,
                timeout_seconds=self.timeout_seconds,
                maximum_requests=self.maximum_requests,
                maximum_combined_tokens=self.maximum_combined_tokens,
            )
        return super()._get_pipeline()
