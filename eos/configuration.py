"""维护中的项目配置所用的 YAML 读取工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config_mapping(path: str | Path) -> Dict[str, Any]:
    """读取 YAML 映射，兼容历史 JSON 输入。"""
    source = Path(path)
    with source.open(encoding="utf-8-sig") as handle:
        if source.suffix.lower() in {".yaml", ".yml"}:
            payload = yaml.safe_load(handle)
        elif source.suffix.lower() == ".json":
            payload = json.load(handle)
        else:
            raise ValueError(f"不支持的配置格式：{source}")
    if not isinstance(payload, dict):
        raise ValueError(f"配置顶层必须是映射：{source}")
    return payload
