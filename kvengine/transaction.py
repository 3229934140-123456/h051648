import threading
from typing import Optional

from kvengine.memtable import TOMBSTONE


class Transaction:
    def __init__(self, engine, txn_id: int):
        self._engine = engine
        self._txn_id = txn_id
        self._buffer: dict[bytes, bytes] = {}
        self._lock = threading.Lock()
        self._state = "active"
        self._engine._wal.append_begin(txn_id)

    def put(self, key: bytes, value: bytes):
        with self._lock:
            if self._state != "active":
                raise RuntimeError(f"Transaction is {self._state}, cannot put")
            self._buffer[key] = value
            self._engine._wal.append_put(key, value, self._txn_id)

    def delete(self, key: bytes):
        with self._lock:
            if self._state != "active":
                raise RuntimeError(f"Transaction is {self._state}, cannot delete")
            self._buffer[key] = TOMBSTONE
            self._engine._wal.append_delete(key, self._txn_id)

    def get(self, key: bytes) -> Optional[bytes]:
        with self._lock:
            if self._state != "active":
                raise RuntimeError(f"Transaction is {self._state}, cannot get")
            if key in self._buffer:
                val = self._buffer[key]
                if val is TOMBSTONE:
                    return None
                return val
        return self._engine.get(key)

    def commit(self):
        should_compact = False
        with self._lock:
            if self._state != "active":
                raise RuntimeError(f"Transaction is {self._state}, cannot commit")
            if not self._buffer:
                self._state = "committed"
                self._engine._wal.append_commit(self._txn_id)
                self._engine._end_txn(self._txn_id)
                return

            with self._engine._lock:
                for key, value in self._buffer.items():
                    if value is TOMBSTONE:
                        self._engine._active_memtable.delete(key)
                    else:
                        self._engine._active_memtable.put(key, value)
                if self._engine._active_memtable.is_full():
                    self._engine._freeze_and_flush()
                    should_compact = True

            self._engine._wal.append_commit(self._txn_id)
            self._state = "committed"
            self._engine._end_txn(self._txn_id)

        if should_compact:
            self._engine._compactor.maybe_compact()

    def rollback(self):
        with self._lock:
            if self._state != "active":
                raise RuntimeError(f"Transaction is {self._state}, cannot rollback")
            self._buffer.clear()
            self._engine._wal.append_abort(self._txn_id)
            self._state = "rolled_back"
            self._engine._end_txn(self._txn_id)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._state == "active":
            if exc_type is not None:
                try:
                    self.rollback()
                except Exception:
                    pass
            else:
                try:
                    self.commit()
                except Exception:
                    pass
        return False

    @property
    def txn_id(self) -> int:
        return self._txn_id

    @property
    def state(self) -> str:
        return self._state
