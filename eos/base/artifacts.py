"""Shared persistence for generated programs and final search results."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from eos.base.models import AlgorithmArtifact


def _artifact_path(root, artifact_id):
    if not isinstance(artifact_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', artifact_id):
        raise ValueError('Invalid algorithm artifact identifier')
    return Path(root) / 'artifacts' / (artifact_id + '.json')


def validate_artifact(artifact):
    """Check the shared representation before saving or executing source."""
    _artifact_path('.', artifact.artifact_id)
    if type(artifact.version) is not int or artifact.version != 1:
        raise ValueError('Unsupported algorithm artifact version')
    if not isinstance(artifact.source, str) or not isinstance(artifact.metadata, dict):
        raise ValueError('Algorithm source must be text and metadata must be a mapping')
    actual = hashlib.sha256(artifact.source.encode('utf-8')).hexdigest()
    if actual != artifact.source_sha256:
        raise ValueError('Algorithm artifact hash mismatch: %s' % artifact.artifact_id)
    if not isinstance(artifact.kind, str) or not artifact.kind:
        raise ValueError('Algorithm artifact kind must be a nonempty string')


def create_artifact(kind, source, **fields):
    """Create the common source record used by every search method."""
    digest = hashlib.sha256(source.encode('utf-8')).hexdigest()
    artifact = AlgorithmArtifact(
        artifact_id=f'{kind}-{digest[:12]}', method_family=kind,
        source=source, source_sha256=digest, kind=kind, **fields,
    )
    validate_artifact(artifact)
    return artifact


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_artifact(root, artifact):
    """Validate and atomically write one generated program record."""
    validate_artifact(artifact)
    path = _artifact_path(root, artifact.artifact_id)
    _write_json(path, asdict(artifact))
    return path


def load_artifact(root, artifact_id):
    """Read a generated program and verify its recorded source hash."""
    path = _artifact_path(root, artifact_id)
    with path.open(encoding='utf-8') as handle:
        artifact = AlgorithmArtifact(**json.load(handle))
    if artifact.artifact_id != artifact_id:
        raise ValueError('Artifact identifier does not match its filename')
    validate_artifact(artifact)
    return artifact


def save_final_program(root, result, artifacts):
    """Save selected programs before publishing their final result manifest.

    Args:
        root: Design output directory.
        result: Result metadata including workflow, status, and run statistics.
        artifacts: Selected final program records, including composed components.

    Returns:
        Path to the atomically written design_result.json.
    """
    artifacts = tuple(artifacts)
    ids = [item.artifact_id for item in artifacts]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate final algorithm artifact identifiers')
    for artifact in artifacts:
        validate_artifact(artifact)
    for artifact in artifacts:
        save_artifact(root, artifact)
    path = Path(root) / 'design_result.json'
    _write_json(path, dict(result, artifact_ids=ids))
    return path


def load_final_program(root):
    """Load the final result and its verified programs without invoking an LLM."""
    with (Path(root) / 'design_result.json').open(encoding='utf-8') as handle:
        result = json.load(handle)
    ids = result.get('artifact_ids', [])
    if not isinstance(ids, list) or not ids:
        raise ValueError('No frozen algorithm artifact in design result: %s' % root)
    if any(not isinstance(value, str) for value in ids) or len(ids) != len(set(ids)):
        raise ValueError('Invalid final algorithm artifact identifiers')
    return result, [load_artifact(root, artifact_id) for artifact_id in ids]
