import os
import threading
from typing import Optional

from kvengine.wal import WAL, OP_PUT, OP_DELETE, TXN_ID_NONE
from kvengine.memtable import MemTable, FrozenMemTable, TOMBSTONE
from kvengine.disk_manager import DiskManager
from kvengine.read_merge import ReadMerge
from kvengine.compactor import Compactor
from kvengine.transaction import Transaction


class _Snapshot:
    __slots__ = ("active_memtable", "frozen_memtables", "sst_readers")

    def __init__(
        self,
        active_memtable: MemTable,
        frozen_memtables: list,
        sst_readers: list,
    ):
        self.active_memtable = active_memtable
        self.frozen_memtables = list(frozen_memtables)
        self.sst_readers = list(sst_readers)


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
        self._next_txn_id = 1
        self._active_txns: dict[int, Transaction] = {}

        self._recover()

        if background_compact:
            self._compactor.start_background()

    def _recover(self):
        records = self._wal.recover_committed()
        if not records:
            return
        for rec in records:
            if rec.op == OP_PUT:
                self._active_memtable.put(rec.key, rec.value)
            elif rec.op == OP_DELETE:
                self._active_memtable.delete(rec.key)
        if self._active_memtable.is_full():
            self._freeze_and_flush()

    def _snapshot(self) -> _Snapshot:
        with self._lock:
            return _Snapshot(
                self._active_memtable,
                self._frozen_memtables,
                self._disk_manager.get_table_readers(),
            )

    def begin(self) -> Transaction:
        with self._lock:
            txn_id = self._next_txn_id
            self._next_txn_id += 1
        txn = Transaction(self, txn_id)
        self._active_txns[txn_id] = txn
        return txn

    def _end_txn(self, txn_id: int):
        with self._lock:
            self._active_txns.pop(txn_id, None)

    def put(self, key: bytes, value: bytes):
        should_compact = False
        with self._lock:
            self._wal.append_put(key, value)
            self._active_memtable.put(key, value)
            if self._active_memtable.is_full():
                self._freeze_and_flush()
                should_compact = True
        if should_compact:
            self._compactor.maybe_compact()

    def get(self, key: bytes) -> Optional[bytes]:
        snap = self._snapshot()
        return ReadMerge.get(
            key,
            snap.active_memtable,
            snap.frozen_memtables,
            snap.sst_readers,
        )

    def delete(self, key: bytes):
        should_compact = False
        with self._lock:
            self._wal.append_delete(key)
            self._active_memtable.delete(key)
            if self._active_memtable.is_full():
                self._freeze_and_flush()
                should_compact = True
        if should_compact:
            self._compactor.maybe_compact()

    def scan(self) -> list[tuple[bytes, bytes]]:
        snap = self._snapshot()
        return ReadMerge.scan_all(
            snap.active_memtable,
            snap.frozen_memtables,
            snap.sst_readers,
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
            for txn in list(self._active_txns.values()):
                try:
                    txn.rollback()
                except Exception:
                    pass
            self._active_txns.clear()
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
