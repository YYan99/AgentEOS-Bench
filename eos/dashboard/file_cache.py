"""Bounded file caches and append-only journal reading for live dashboards."""

import json
from collections import OrderedDict
from copy import deepcopy
from threading import RLock


def file_signature(path):
    try:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except FileNotFoundError:
        return None


_lock = RLock()
_json_files = OrderedDict()
_journals = OrderedDict()


def _remember(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def copy_json(value, memo=None):
    """Copy JSON containers once, preserving aliases without copying scalars."""
    kind = type(value)
    if kind in (str, int, float, bool, type(None)):
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is dict:
        result = {}
        memo[identity] = result
        for key, item in value.items():
            result[key] = copy_json(item, memo)
        return result
    if kind is list:
        result = []
        memo[identity] = result
        result.extend(copy_json(item, memo) for item in value)
        return result
    return deepcopy(value, memo)


def read_json(path, *, owned=True):
    """Read once per signature. Borrowed values must never be mutated or exposed."""
    with _lock:
        try:
            signature = file_signature(path)
            if signature is None:
                _json_files.pop(path, None)
                return None, None
            cached = _json_files.get(path)
            if cached is not None and cached[0] == signature:
                return (copy_json(cached[1]) if owned else cached[1]), None
            with path.open('r', encoding='utf-8-sig') as handle:
                value = json.load(handle)
            _remember(_json_files, path, (signature, value), 256)
            return (copy_json(value) if owned else value), None
        except FileNotFoundError:
            return None, None
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return None, f'Unable to read {path}: {exc}'


class _Journal:
    def __init__(self):
        self.signature = None
        self.offset = 0
        self.line = 0
        self.records = []
        self.warnings = []
        self.head = b''
        self.tail = b''
        self.last_result = ([], [])

    def read(self, path):
        signature = file_signature(path)
        if signature is None:
            self.__init__()
            return [], []
        if signature == self.signature:
            return self.last_result
        with path.open('rb') as handle:
            append = (self.signature is not None
                      and signature[:2] == self.signature[:2]
                      and signature[2] > self.signature[2])
            if append:
                # Detect replacement/truncation followed by regrowth. Normal
                # refreshes read only small boundary samples and the new suffix.
                append = handle.read(len(self.head)) == self.head
                handle.seek(max(0, self.offset - len(self.tail)))
                append = append and handle.read(len(self.tail)) == self.tail
            if not append:
                self.__init__()
            handle.seek(self.offset)
            extra_records, extra_warnings = [], []
            while True:
                raw = handle.readline()
                if not raw:
                    break
                complete = raw.endswith(b'\n')
                line = self.line + 1
                records = self.records if complete else extra_records
                warnings = self.warnings if complete else extra_warnings
                try:
                    text = raw.decode('utf-8-sig' if self.offset == 0 else 'utf-8').strip()
                    if text:
                        item = json.loads(text)
                        if isinstance(item, dict):
                            records.append(item)
                        else:
                            warnings.append(f'{path} line {line} is not a JSON object, ignored.')
                except (UnicodeError, json.JSONDecodeError) as exc:
                    warnings.append(f'{path} line {line} is temporarily unparseable: {exc}')
                if not complete:
                    # A valid final line without newline is visible, but remains
                    # provisional so later appends cannot duplicate or lose it.
                    break
                self.offset = handle.tell()
                self.line = line
            handle.seek(0)
            self.head = handle.read(min(256, self.offset))
            handle.seek(max(0, self.offset - 256))
            self.tail = handle.read(min(256, self.offset))
        self.signature = signature
        self.last_result = (self.records + extra_records, self.warnings + extra_warnings)
        return self.last_result


def read_jsonl(path):
    """Return internal immutable-by-convention records for the data projection."""
    with _lock:
        journal = _journals.get(path) or _Journal()
        _remember(_journals, path, journal, 4)
        try:
            return journal.read(path)
        except (OSError, UnicodeError) as exc:
            return [], [f'Unable to read {path}: {exc}']


def clear_file_cache():
    with _lock:
        _json_files.clear()
        _journals.clear()
