import threading
from typing import Optional

TOMBSTONE = b"__TOMBSTONE__"


class MemTable:
    def __init__(self, max_size: int = 4 * 1024 * 1024):
        self._data: dict[bytes, bytes] = {}
        self._size = 0
        self._max_size = max_size
        self._lock = threading.RLock()

    def put(self, key: bytes, value: bytes):
        with self._lock:
            if key in self._data:
                self._size -= len(self._data[key])
            self._data[key] = value
            self._size += len(key) + len(value)

    def delete(self, key: bytes):
        with self._lock:
            if key in self._data:
                self._size -= len(self._data[key])
            self._data[key] = TOMBSTONE
            self._size += len(key) + len(TOMBSTONE)

    def get(self, key: bytes) -> Optional[bytes]:
        with self._lock:
            val = self._data.get(key)
            if val is None:
                return None
            if val is TOMBSTONE:
                return TOMBSTONE
            return val

    def is_full(self) -> bool:
        with self._lock:
            return self._size >= self._max_size

    def items_sorted(self) -> list[tuple[bytes, bytes]]:
        with self._lock:
            return sorted(self._data.items(), key=lambda x: x[0])

    def clear(self):
        with self._lock:
            self._data.clear()
            self._size = 0

    @property
    def size(self) -> int:
        with self._lock:
            return self._size

    def __len__(self):
        with self._lock:
            return len(self._data)


class FrozenMemTable:
    def __init__(self, memtable: MemTable):
        self._items: list[tuple[bytes, bytes]] = memtable.items_sorted()

    def get(self, key: bytes) -> Optional[bytes]:
        lo, hi = 0, len(self._items)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._items[mid][0] < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(self._items) and self._items[lo][0] == key:
            val = self._items[lo][1]
            if val is TOMBSTONE:
                return TOMBSTONE
            return val
        return None

    def items(self) -> list[tuple[bytes, bytes]]:
        return list(self._items)

    def __len__(self):
        return len(self._items)
