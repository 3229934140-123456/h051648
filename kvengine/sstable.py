import struct
import os
import threading
from typing import Optional

from kvengine.memtable import TOMBSTONE

INDEX_ENTRY_FORMAT = "!IIQ"
INDEX_ENTRY_SIZE = struct.calcsize(INDEX_ENTRY_FORMAT)

FOOTER_FORMAT = "!QQ"
FOOTER_SIZE = struct.calcsize(FOOTER_FORMAT)

MAGIC = 0x4B565354


class SSTableWriter:
    def __init__(self, path: str):
        self._path = path
        self._fd = open(path, "wb")
        self._index: list[tuple[bytes, int, int]] = []
        self._offset = 0

    def write_entry(self, key: bytes, value: bytes):
        key_len = len(key)
        val_len = len(value)
        entry = struct.pack("!II", key_len, val_len) + key + value
        self._index.append((key, self._offset, len(entry)))
        self._fd.write(entry)
        self._offset += len(entry)

    def finish(self) -> str:
        index_offset = self._offset
        for key, data_offset, data_len in self._index:
            self._fd.write(
                struct.pack(
                    INDEX_ENTRY_FORMAT,
                    len(key),
                    data_len,
                    data_offset,
                )
            )
            self._fd.write(key)
        index_size = self._offset - index_offset + len(self._index) * (INDEX_ENTRY_SIZE)
        self._fd.write(struct.pack(FOOTER_FORMAT, index_offset, MAGIC))
        self._fd.flush()
        os.fsync(self._fd.fileno())
        self._fd.close()
        return self._path


class SSTableReader:
    def __init__(self, path: str):
        self._path = path
        self._fd = open(path, "rb")
        self._lock = threading.Lock()
        self._index_offset: int = 0
        self._sparse_index: list[tuple[bytes, int, int]] = []
        self._load_footer_and_index()

    def _load_footer_and_index(self):
        self._fd.seek(-FOOTER_SIZE, 2)
        footer = self._fd.read(FOOTER_SIZE)
        index_offset, magic = struct.unpack(FOOTER_FORMAT, footer)
        assert magic == MAGIC, f"Invalid SSTable magic: {magic:#x}"
        self._index_offset = index_offset
        self._fd.seek(index_offset)
        pos = index_offset
        file_size = os.path.getsize(self._path)
        while pos + FOOTER_SIZE < file_size:
            key_len_raw = self._fd.read(4)
            if not key_len_raw or len(key_len_raw) < 4:
                break
            rest = self._fd.read(INDEX_ENTRY_SIZE - 4)
            if len(rest) < INDEX_ENTRY_SIZE - 4:
                break
            entry_data = key_len_raw + rest
            key_len, data_len, data_offset = struct.unpack(INDEX_ENTRY_FORMAT, entry_data)
            key = self._fd.read(key_len)
            if len(key) < key_len:
                break
            self._sparse_index.append((key, data_offset, data_len))
            pos += INDEX_ENTRY_SIZE + key_len

    def get(self, key: bytes) -> Optional[bytes]:
        with self._lock:
            lo, hi = 0, len(self._sparse_index)
            while lo < hi:
                mid = (lo + hi) // 2
                if self._sparse_index[mid][0] < key:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < len(self._sparse_index) and self._sparse_index[lo][0] == key:
                _, data_offset, data_len = self._sparse_index[lo]
                self._fd.seek(data_offset)
                entry_data = self._fd.read(data_len)
                k_len, v_len = struct.unpack("!II", entry_data[:8])
                v = entry_data[8 + k_len : 8 + k_len + v_len]
                if v == TOMBSTONE:
                    return TOMBSTONE
                return v
            return None

    def iter_all(self) -> list[tuple[bytes, bytes]]:
        with self._lock:
            result = []
            self._fd.seek(0)
            pos = 0
            while pos < self._index_offset:
                header = self._fd.read(8)
                if not header or len(header) < 8:
                    break
                k_len, v_len = struct.unpack("!II", header)
                k = self._fd.read(k_len)
                v = self._fd.read(v_len)
                result.append((k, v))
                pos += 8 + k_len + v_len
            return result

    def close(self):
        self._fd.close()

    @property
    def path(self) -> str:
        return self._path
