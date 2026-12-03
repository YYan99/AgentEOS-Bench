"""Cache immutable JSON text while detecting changes to instance inputs."""

import json
from dataclasses import asdict, dataclass, fields

from eos.base.models import Candidate, Instance, Task


@dataclass(frozen=True)
class _SerializedInstance:
    key: tuple
    # Keep records alive so object IDs cannot be recycled while the key is cached.
    records: tuple
    text: str


def serialized_instance(instance: Instance) -> str:
    """Reuse one payload per instance; each child still decodes a fresh object."""
    candidates, tasks = tuple(instance.candidates), tuple(instance.tasks)
    # Only standard frozen records have the scalar-field immutability contract.
    cacheable = (type(instance) is Instance
                 and all(type(row) is Candidate for row in candidates)
                 and all(type(row) is Task for row in tasks))
    if not cacheable:
        return json.dumps(instance.to_dict(), ensure_ascii=False)
    metadata = {item.name: getattr(instance, item.name) for item in fields(instance)
                if item.name not in {'candidates', 'tasks', 'satellites'}}
    # Satellite capabilities and configuration can contain mutable nested lists.
    metadata['satellites'] = [asdict(row) for row in instance.satellites]
    key = (tuple(map(id, candidates)), tuple(map(id, tasks)),
           json.dumps(metadata, ensure_ascii=False))
    cached = getattr(instance, '_execution_serialization', None)
    if isinstance(cached, _SerializedInstance) and cached.key == key:
        return cached.text
    text = json.dumps(instance.to_dict(), ensure_ascii=False)
    # Publish a complete immutable entry; concurrent evaluations may safely reuse it.
    instance._execution_serialization = _SerializedInstance(key, (candidates, tasks), text)
    return text
