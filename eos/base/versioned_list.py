"""Owned instance collections with constant-time mutation revisions."""


class VersionedList(list):
    """Track list mutations; instance construction takes ownership of its rows.

    Elements must be frozen records. Revisions are internal and are not part of
    the instance's serialized schema. Invalidate before operations that may fail
    after partially modifying a list, such as extend or sort.
    """

    def __init__(self, values=()):
        super().__init__(values)
        self.revision = 0

    def _changed(self):
        self.revision = getattr(self, 'revision', 0) + 1

    def __setitem__(self, key, value):
        self._changed()
        return super().__setitem__(key, value)

    def __delitem__(self, key):
        self._changed()
        return super().__delitem__(key)

    def append(self, value):
        self._changed()
        return super().append(value)

    def extend(self, values):
        self._changed()
        return super().extend(values)

    def insert(self, index, value):
        self._changed()
        return super().insert(index, value)

    def pop(self, index=-1):
        self._changed()
        return super().pop(index)

    def remove(self, value):
        self._changed()
        return super().remove(value)

    def clear(self):
        self._changed()
        return super().clear()

    def reverse(self):
        self._changed()
        return super().reverse()

    def sort(self, *, key=None, reverse=False):
        self._changed()
        return super().sort(key=key, reverse=reverse)

    def __iadd__(self, values):
        self.extend(values)
        return self

    def __imul__(self, count):
        self._changed()
        return super().__imul__(count)
