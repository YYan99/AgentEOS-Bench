"""Candidate records persisted by independent random sampling."""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class _ScoredCandidate:
    source: str
    source_sha256: str
    generation: int
    mean_reward: float
    legality_rate: float
    per_instance: List[Dict[str, Any]] = field(default_factory=list)
    parent_ids: List[str] = field(default_factory=list)
    artifact_id: str = ""
    error: str = ""
    fnle: str = ""
