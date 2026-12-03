"""实验脚本共用的文件和模型读取函数。"""

from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List
from eos.base.llm import ResponseFileClient
from eos.base.llm import create_llm_client
from eos.base.llm import redact_api_url
from eos.configuration import load_config_mapping


DESIGN_CONFIG = Path(__file__).resolve().parent / "configs/design_engine.yaml"


def load_design_base_config():
    """Load service defaults selected by the experiment layer."""
    return load_config_mapping(DESIGN_CONFIG)


def _write_json(path: str, payload: object) -> None:

    def finite_json(value):
        if isinstance(value, float) and (not math.isfinite(value)):
            return None
        if isinstance(value, dict):
            return {key: finite_json(item) for (key, item) in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite_json(item) for item in value]
        return value
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(finite_json(payload), handle, ensure_ascii=False, indent=2, allow_nan=False)


def _arg_or_config(args: argparse.Namespace, name: str, config: Dict[str, object], default):
    value = getattr(args, name, None)
    return value if value is not None else config.get(name, default)


def _configured_llm_client(args, config: Dict[str, object], response_dir=None):
    """Select adapter based on CLI/JSON configuration; provider switching does not inherit addresses or keys from other providers."""
    config_provider = str(config.get('provider', 'openai_compatible'))
    cli_provider = getattr(args, 'provider', None)
    provider = str(cli_provider or config_provider)
    same_provider = provider.lower() == config_provider.lower()
    api_base_url = getattr(args, 'api_base_url', None)
    if api_base_url is None and same_provider:
        api_base_url = config.get('api_base_url')
    if api_base_url is None:
        api_base_url = {'openai_compatible': 'https://api.openai.com/v1', 'openai': 'https://api.openai.com/v1', 'anthropic': 'https://api.anthropic.com', 'ollama': 'http://127.0.0.1:11434'}.get(provider.lower())
    api_key = getattr(args, 'api_key', None)
    if api_key is None and same_provider:
        api_key = config.get('api_key')
    api_key_env = getattr(args, 'api_key_env', None)
    if api_key_env is None and same_provider:
        api_key_env = config.get('api_key_env')
    provider_options = config.get('provider_options', {}) if same_provider else {}
    if not isinstance(provider_options, dict):
        raise ValueError('provider_options must be a JSON object')
    if response_dir:
        return (ResponseFileClient(str(response_dir)), {'provider': 'response_file', 'api_base_url': None})
    if not api_key:
        env_name = api_key_env or {'anthropic': 'ANTHROPIC_API_KEY', 'ollama': 'OLLAMA_API_KEY', 'openai': 'OPENAI_API_KEY', 'openai_compatible': 'OPENAI_API_KEY'}.get(provider.lower())
        api_key = os.environ.get(env_name, '') if env_name else ''
    client = create_llm_client(provider, api_base_url=api_base_url, api_key=api_key, api_key_env=api_key_env, provider_options=provider_options)
    return (client, {'provider': provider, 'api_base_url': redact_api_url(api_base_url)})


def _instance_paths(value: str) -> List[str]:
    values = value if isinstance(value, (list, tuple)) else (value or '').split(',')
    return [item.strip() for item in values if item.strip()]


def _absolute_paths(paths: List[str]) -> List[str]:
    return [os.path.abspath(os.path.expanduser(path)) for path in paths]


