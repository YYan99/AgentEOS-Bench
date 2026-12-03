"""Content-addressed checkpoint state with bounded history pages."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


class StateStore:
    """Store repeated text and history pages once, preserving their JSON values."""

    PAGE_SIZE = 64

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._written = set()
        self.bytes_written = 0

    def _put(self, value):
        raw = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        digest = hashlib.sha256(raw).hexdigest()
        target = self.directory / (digest + '.json')
        if digest not in self._written:
            if not target.exists():
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as handle:
                        temporary = Path(handle.name)
                        handle.write(raw)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temporary, target)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
                self.bytes_written += len(raw)
            self._written.add(digest)
        return digest

    def _get(self, digest):
        raw = (self.directory / (digest + '.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Checkpoint content hash mismatch: %s' % digest)
        return json.loads(raw)

    def pack(self, value, key=''):
        """Externalize source text and split growing lists into immutable pages."""
        if isinstance(value, str):
            source_field = (key in {'source', 'body', 'code', 'program'}
                            or key.endswith(('_source', '_sources')))
            if len(value) > 256 or source_field:
                return {'$checkpoint_text': self._put(value)}
            return value
        if isinstance(value, dict):
            packed = {name: self.pack(child, str(name)) for name, child in value.items()}
            if len(packed) > self.PAGE_SIZE:
                items = list(packed.items())
                return {'$checkpoint_map': [
                    self._put(dict(items[index:index + self.PAGE_SIZE]))
                    for index in range(0, len(items), self.PAGE_SIZE)
                ]}
            return packed
        if isinstance(value, (list, tuple)):
            packed = [self.pack(child, key) for child in value]
            if len(packed) > self.PAGE_SIZE:
                return {'$checkpoint_pages': [
                    self._put(packed[index:index + self.PAGE_SIZE])
                    for index in range(0, len(packed), self.PAGE_SIZE)
                ]}
            return packed
        return value

    def unpack(self, value):
        """Verify every referenced object before restoring its original value."""
        if isinstance(value, dict):
            if set(value) == {'$checkpoint_text'}:
                return self._get(value['$checkpoint_text'])
            if set(value) == {'$checkpoint_pages'}:
                return [self.unpack(item) for digest in value['$checkpoint_pages']
                        for item in self._get(digest)]
            if set(value) == {'$checkpoint_map'}:
                return {key: self.unpack(child) for digest in value['$checkpoint_map']
                        for key, child in self._get(digest).items()}
            return {key: self.unpack(child) for key, child in value.items()}
        if isinstance(value, list):
            return [self.unpack(child) for child in value]
        return value
