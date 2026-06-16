import os
import threading
from typing import Optional

from kvengine.wal import WAL, OP_PUT, OP_DELETE
from kvengine.memtable import MemTable, FrozenMemTable, TOMBSTONE
from kvengine.disk_manager import DiskManager
from kvengine.read_merge import ReadMerge
from kvengine.compactor import Compactor


class KVEngine:
    def __init__(
        self,
        data_dir: str,
        memtable_size: int = 4 * 1024 * 1024,
        compact_threshold: int = 4,
        background_compact: bool = True,
    ):
        self._data_dir = data_dir
        self._memtable_size = memtable_size
        os.makedirs(data_dir, exist_ok=True)

        wal_path = os.path.join(data_dir, "wal.log")
        self._wal = WAL(wal_path)
        self._active_memtable = MemTable(max_size=memtable_size)
        self._frozen_memtables: list[FrozenMemTable] = []
        self._disk_manager = DiskManager(data_dir)
        self._compactor = Compactor(self._disk_manager, compact_threshold=compact_threshold)
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._closed = False

        self._recover()

        if background_compact:
            self._compactor.start_background()

    def _recover(self):
        records = self._wal.recover()
        if not records:
            return
        for rec in records:
            if rec.op == OP_PUT:
                self._active_memtable.put(rec.key, rec.value)
            elif rec.op == OP_DELETE:
                self._active_memtable.delete(rec.key)
        if self._active_memtable.is_full():
            self._freeze_and_flush()

    def put(self, key: bytes, value: bytes):
        with self._lock:
            self._wal.append(OP_PUT, key, value)
            self._active_memtable.put(key, value)
            if self._active_memtable.is_full():
                self._freeze_and_flush()
                self._compactor.maybe_compact()

    def get(self, key: bytes) -> Optional[bytes]:
        with self._lock:
            readers = self._disk_manager.get_table_readers()
            return ReadMerge.get(
                key,
                self._active_memtable,
                self._frozen_memtables,
                readers,
            )

    def delete(self, key: bytes):
        with self._lock:
            self._wal.append(OP_DELETE, key, b"")
            self._active_memtable.delete(key)
            if self._active_memtable.is_full():
                self._freeze_and_flush()
                self._compactor.maybe_compact()

    def scan(self) -> list[tuple[bytes, bytes]]:
        with self._lock:
            readers = self._disk_manager.get_table_readers()
            return ReadMerge.scan_all(
                self._active_memtable,
                self._frozen_memtables,
                readers,
            )

    def _freeze_and_flush(self):
        frozen = FrozenMemTable(self._active_memtable)
        self._frozen_memtables.insert(0, frozen)
        self._active_memtable = MemTable(max_size=self._memtable_size)

        items = frozen.items()
        if items:
            self._disk_manager.flush_items(items, level=0)
            self._frozen_memtables.remove(frozen)

        self._wal.reset()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._compactor.stop_background()
        with self._lock:
            if len(self._active_memtable) > 0:
                frozen = FrozenMemTable(self._active_memtable)
                items = frozen.items()
                if items:
                    self._disk_manager.flush_items(items, level=0)
                self._active_memtable = MemTable(max_size=self._memtable_size)
            for fm in list(self._frozen_memtables):
                items = fm.items()
                if items:
                    self._disk_manager.flush_items(items, level=0)
            self._frozen_memtables.clear()
            self._wal.close()
            self._disk_manager.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def table_count(self) -> int:
        return self._disk_manager.table_count
