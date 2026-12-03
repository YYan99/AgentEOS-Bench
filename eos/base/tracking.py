"""Events, function samples, external tracking, and unified run summaries."""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import threading
import tempfile
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Mapping
from typing import Optional
from typing import Protocol
from typing import Sequence
from typing import Tuple


class Tracker(Protocol):
    """Tracker interface that receives events and releases resources at the end of the experiment."""

    def log_event(self, event: Mapping[str, Any]) -> None:
        ...

    def finish(self) -> None:
        ...


class LocalJSONLTracker:
    """Append complete events one by one to ``events.jsonl`` in the run directory."""

    def __init__(self, run_dir: os.PathLike[str] | str, filename: str = "events.jsonl") -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / filename
        self._lock = threading.Lock()
        self._finished = False

    def log_event(self, event: Mapping[str, Any]) -> None:
        line = json.dumps(dict(event), ensure_ascii=False, separators=(",", ":"), default=str)
        with self._lock:
            if self._finished:
                raise RuntimeError("Tracker is closed, cannot continue writing events")
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.write("\n")

    def finish(self) -> None:
        with self._lock:
            self._finished = True


_SAFE_METADATA_KEYS = (
    "type", "event", "workflow", "phase", "stage", "status", "split",
    "design_object", "provider", "model", "run_id", "dataset",
)
_SAFE_METADATA_VALUE = re.compile(r"^[\w .:/+@-]{1,160}$", re.UNICODE)
_SAFE_TAG_PART = re.compile(r"[^A-Za-z0-9_.-]+")
_SENSITIVE_KEY_PARTS = (
    "api_key", "authorization", "password", "credential", "secret",
    "prompt", "response", "request", "message", "content", "source", "code",
)
_SAFE_TOKEN_COUNT_KEY = re.compile(
    r"^(?:prompt|completion|response|input|output|total)_tokens?$", re.IGNORECASE
)
_SECRET_VALUE = re.compile(r"(?i)(?:sk-[a-z0-9]{16,}|api[_-]?key\s*[:=]|password\s*[:=])")


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    if _SAFE_TOKEN_COUNT_KEY.fullmatch(normalized):
        return False
    return any(part in normalized for part in _SENSITIVE_KEY_PARTS)


def _event_name(event: Mapping[str, Any]) -> str:
    value = event.get("type", event.get("event", "event"))
    if not isinstance(value, (str, int, float)):
        value = "event"
    name = _SAFE_TAG_PART.sub("_", str(value)).strip("_.-")[:80]
    return name or "event"


def _event_step(event: Mapping[str, Any], fallback: int) -> int:
    for key in ("global_step", "step", "generation", "iteration", "evaluation"):
        value = event.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)) and value >= 0:
            return int(value)
    return fallback


def _safe_scalars(event: Mapping[str, Any]) -> Dict[str, float]:
    """Flatten safe numerical fields; the entire subtree corresponding to sensitive fields is discarded."""
    result: Dict[str, float] = {}

    def visit(value: Any, path: Tuple[str, ...]) -> None:
        if isinstance(value, Mapping):
            for raw_key, child in value.items():
                key = str(raw_key)
                if _is_sensitive_key(key):
                    continue
                visit(child, path + (key,))
            return
        if isinstance(value, (list, tuple)):
            return
        if isinstance(value, bool):
            number = float(value)
        elif isinstance(value, (int, float)):
            number = float(value)
        else:
            return
        if not math.isfinite(number):
            return
        safe_parts = []
        for part in path:
            safe_part = _SAFE_TAG_PART.sub("_", part).strip("_.-")[:80]
            if not safe_part:
                return
            safe_parts.append(safe_part)
        if safe_parts:
            result["/".join(safe_parts)] = number

    visit(event, ())
    return result


def _safe_metadata(event: Mapping[str, Any]) -> Dict[str, str]:
    metadata: Dict[str, str] = {}
    for key in _SAFE_METADATA_KEYS:
        value = event.get(key)
        if not isinstance(value, str):
            continue
        candidate = value.strip()[:160]
        if candidate and _SAFE_METADATA_VALUE.fullmatch(candidate) and not _SECRET_VALUE.search(candidate):
            metadata[key] = candidate
    return metadata


class TensorBoardTracker:
    """Record scalars via TensorBoardX or PyTorch's SummaryWriter."""

    def __init__(self, log_dir: os.PathLike[str] | str) -> None:
        try:
            module = importlib.import_module("tensorboardX")
            writer_type = module.SummaryWriter
        except (ImportError, AttributeError):
            try:
                module = importlib.import_module("torch.utils.tensorboard")
                writer_type = module.SummaryWriter
            except (ImportError, AttributeError) as exc:
                raise RuntimeError(
                    "TensorBoard 跟踪需要安装 requirements.txt 中的依赖"
                ) from exc
        self._writer = writer_type(log_dir=str(log_dir))
        self._event_count = 0
        self._finished = False

    def log_event(self, event: Mapping[str, Any]) -> None:
        if self._finished:
            raise RuntimeError("Tracker is closed, cannot continue writing events")
        event_name = _event_name(event)
        step = _event_step(event, self._event_count)
        for key, value in _safe_scalars(event).items():
            self._writer.add_scalar("metrics/{}/{}".format(event_name, key), value, step)
        for key, value in _safe_metadata(event).items():
            self._writer.add_text("metadata/{}".format(key), value, step)
        self._event_count += 1

    def finish(self) -> None:
        if not self._finished:
            self._writer.flush()
            self._writer.close()
            self._finished = True


class WandBTracker:
    """Record safe scalars and restricted metadata via W&B, without uploading complete experiment events."""

    def __init__(
        self,
        project: Optional[str] = None,
        name: Optional[str] = None,
        entity: Optional[str] = None,
        run_dir: Optional[os.PathLike[str] | str] = None,
        mode: Optional[str] = None,
    ) -> None:
        try:
            wandb = importlib.import_module("wandb")
        except ImportError as exc:
            raise RuntimeError(
                "W&B 跟踪需要安装 requirements.txt 中的依赖"
            ) from exc
        options: Dict[str, Any] = {}
        if project:
            options["project"] = project
        if name:
            options["name"] = name
        if entity:
            options["entity"] = entity
        if run_dir is not None:
            options["dir"] = str(run_dir)
        if mode:
            options["mode"] = mode
        # Do not pass run configuration or authentication fields; W&B authentication is handled by its standard environment variables/local configuration.
        self._run = wandb.init(**options)
        self._event_count = 0
        self._finished = False

    def log_event(self, event: Mapping[str, Any]) -> None:
        if self._finished:
            raise RuntimeError("Tracker is closed, cannot continue writing events")
        event_name = _event_name(event)
        step = _event_step(event, self._event_count)
        row: Dict[str, Any] = {
            "event/type": event_name,
            **{"metadata/{}".format(key): value for key, value in _safe_metadata(event).items()},
            **{
                "metrics/{}/{}".format(event_name, key): value
                for key, value in _safe_scalars(event).items()
            },
        }
        self._run.log(row, step=step)
        self._event_count += 1

    def finish(self) -> None:
        if not self._finished:
            self._run.finish()
            self._finished = True


def create_trackers(
    config: Optional[Mapping[str, Any]] = None,
    run_dir: Optional[os.PathLike[str] | str] = None,
) -> List[Tracker]:
    """Create trackers according to configuration; local JSONL is always enabled, external backends require explicit selection.

    ``config`` can directly pass tracking configuration, or pass a complete configuration containing a ``tracking`` sub-item.
    Supports ``backends`` as names or lists of names for ``local``, ``tensorboard``, ``wandb``.
    """
    root = dict(config or {})
    nested = root.get("tracking")
    if isinstance(nested, Mapping):
        settings = dict(nested)
    else:
        settings = root

    backends_value = settings.get("backends", settings.get("backend", ("local",)))
    if isinstance(backends_value, str):
        backends: Sequence[str] = (backends_value,)
    else:
        backends = tuple(str(item) for item in backends_value)
    requested = {item.strip().lower() for item in backends if item.strip()}
    unknown = requested - {"local", "tensorboard", "wandb"}
    if unknown:
        raise ValueError("Unknown tracking backend: {}".format(", ".join(sorted(unknown))))

    output_dir = Path(
        run_dir
        or settings.get("run_dir")
        or settings.get("log_dir")
        or "."
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    trackers: List[Tracker] = [LocalJSONLTracker(output_dir)]
    if "tensorboard" in requested:
        tensorboard_cfg = settings.get("tensorboard", {})
        tensorboard_cfg = dict(tensorboard_cfg) if isinstance(tensorboard_cfg, Mapping) else {}
        log_dir = tensorboard_cfg.get("log_dir", output_dir / "tensorboard")
        trackers.append(TensorBoardTracker(log_dir))
    if "wandb" in requested:
        wandb_cfg = settings.get("wandb", {})
        wandb_cfg = dict(wandb_cfg) if isinstance(wandb_cfg, Mapping) else {}
        trackers.append(WandBTracker(
            project=wandb_cfg.get("project", settings.get("wandb_project")),
            name=wandb_cfg.get("name", settings.get("run_name")),
            entity=wandb_cfg.get("entity", settings.get("wandb_entity")),
            run_dir=output_dir,
            mode=wandb_cfg.get("mode", settings.get("wandb_mode")),
        ))
    return trackers


__all__ = [
    "LocalJSONLTracker",
    "TensorBoardTracker",
    "Tracker",
    "WandBTracker",
    "create_trackers",
]


COST_FIELDS = ("llm_calls", "candidate_evaluations", "instance_executions",
               "design_time_s", "solve_time_s")


def _finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_run_result(output_root, *, kind, protocol, status, algorithm=None,
                     algorithms=None, source_status=None, error=None, seed=None,
                     artifacts=None, metrics=None, cost=None, filename="run_result.json"):
    """原子写入 v1 摘要，缺失成本为 null，禁止隐式推断计数或耗时。"""
    if status not in {"complete", "partial", "failed", "invalid", "interrupted", "unknown"}:
        raise ValueError("公共结果状态不受支持：" + str(status))
    payload = _finite_json(dict(schema_version=1, kind=kind, protocol=protocol,
        algorithm=algorithm, algorithms=list(algorithms) if algorithms is not None else None,
        status=status, source_status=source_status, error=error, seed=seed,
        artifacts=dict(artifacts or {}), metrics=metrics,
        cost={key: (cost or {}).get(key) for key in COST_FIELDS}))
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                         suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, root / filename)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return payload


def local_status(status):
    """保留来源状态，同时将已知本地状态映射到公共状态。"""
    return {"complete": "complete", "partial": "partial", "incomplete": "partial",
            "budget_exhausted": "partial", "interrupted": "interrupted",
            "invalid": "invalid", "error": "failed", "failed": "failed"}.get(status, "unknown")
