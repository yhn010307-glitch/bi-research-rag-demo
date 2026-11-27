"""Local-only demo configuration, separate from frozen algorithm defaults."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / 'indices'


@dataclass(frozen=True)
class WebSettings:
    data_dir: Path
    index_dir: Path
    assets_dir: Path = ROOT / 'web'

    @classmethod
    def from_env(cls) -> 'WebSettings':
        from dotenv import dotenv_values, load_dotenv
        # Only the credential has file-first precedence. Keep deployment paths
        # and all other inherited settings unchanged; never rewrite .env.
        private_values = dotenv_values(ROOT / '.env', interpolate=False)
        load_dotenv(ROOT / '.env', override=False)
        os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(ROOT / 'models' / 'tiktoken-cache'))
        if 'DASHSCOPE_API_KEY' in private_values:
            os.environ['DASHSCOPE_API_KEY'] = private_values['DASHSCOPE_API_KEY'] or ''
        return cls(
            Path(os.getenv('WEB_DATA_DIR', str(ROOT / 'data'))).resolve(),
            Path(os.getenv('WEB_INDEX_DIR', str(DEFAULT_INDEX))).resolve(),
        )

    @property
    def snapshot_name(self) -> str:
        return '本地文献索引'
