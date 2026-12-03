"""读取论文实验协议，配置值保存在本模块的 protocols 目录。"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, Optional, Tuple
from eos.configuration import load_config_mapping


@dataclass(frozen=True)
class BenchmarkProtocol:
    """论文协议的已校验配置；各字段由配置文件显式提供。"""

    name: str
    paper_title: str
    method_family: str
    paper_capabilities: Tuple[str, ...]
    implemented_capabilities: Tuple[str, ...]
    coverage_status: str
    workflow: Optional[str]
    profile: Optional[str]
    required_environment: Dict[str, bool]
    default_design_seeds: Tuple[int, ...]
    default_benchmark_seeds: Tuple[int, ...]
    design_budget: Dict[str, float]
    unsupported_reason: Optional[str]


PROTOCOL_DIRECTORY = Path(__file__).with_name('protocols')


def load_protocol(path: Path) -> BenchmarkProtocol:
    """读取完整协议文件，拒绝缺失、未知字段及不符合约定的类型。"""
    path = Path(path)
    data = load_config_mapping(path)
    expected = {field.name for field in fields(BenchmarkProtocol)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError('协议 %s 必须包含且仅包含字段: %s' % (path, ', '.join(sorted(expected))))

    def require(condition, field_name):
        if not condition:
            raise ValueError('协议 %s 的字段 %s 类型或值无效' % (path, field_name))

    for key in ('name', 'paper_title', 'method_family', 'coverage_status'):
        require(isinstance(data[key], str) and bool(data[key]), key)
    require(data['name'] == path.stem, 'name')
    for key in ('workflow', 'profile', 'unsupported_reason'):
        require(data[key] is None or isinstance(data[key], str), key)
    for key in ('paper_capabilities', 'implemented_capabilities'):
        require(isinstance(data[key], list) and all(isinstance(value, str) for value in data[key]), key)
        data[key] = tuple(data[key])
    for key in ('default_design_seeds', 'default_benchmark_seeds'):
        require(isinstance(data[key], list) and bool(data[key]) and all(type(value) is int for value in data[key]), key)
        data[key] = tuple(data[key])
    environment = data['required_environment']
    require(isinstance(environment, dict) and all(isinstance(key, str) and type(value) is bool for key, value in environment.items()), 'required_environment')
    budget = data['design_budget']
    require(isinstance(budget, dict) and all(isinstance(key, str) and type(value) in (int, float) and math.isfinite(value) for key, value in budget.items()), 'design_budget')
    return BenchmarkProtocol(**data)


PAPER_PROTOCOLS = {
    path.stem: load_protocol(path)
    for path in sorted(PROTOCOL_DIRECTORY.glob('*.yaml'))
}


def get_protocol(name: str) -> BenchmarkProtocol:
    """按名称查询论文协议，未知名称保留原错误语义。"""
    try:
        return PAPER_PROTOCOLS[str(name)]
    except KeyError as exc:
        raise ValueError('Unknown paper protocol: %s; available protocols: %s' % (name, ', '.join(sorted(PAPER_PROTOCOLS)))) from exc
