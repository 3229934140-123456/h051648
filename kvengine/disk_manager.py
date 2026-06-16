import os
import json
import threading
import time
from typing import Optional

from kvengine.sstable import SSTableWriter, SSTableReader
from kvengine.memtable import MemTable, TOMBSTONE


class SSTableMeta:
    __slots__ = ("seq", "level", "path")

    def __init__(self, seq: int, level: int, path: str):
        self.seq = seq
        self.level = level
        self.path = path


class DiskManager:
    RETIRED_GRACE_SECONDS = 5.0

    def __init__(self, data_dir: str):
        self._data_dir = data_dir
        self._sst_dir = os.path.join(data_dir, "sst")
        self._manifest_path = os.path.join(data_dir, "manifest.json")
        self._lock = threading.Lock()
        self._next_seq = 1
        self._next_txn_id = 1
        self._tables: list[SSTableMeta] = []
        self._readers: dict[int, SSTableReader] = {}
        self._retired_readers: list[tuple[float, SSTableReader, str]] = []
        os.makedirs(self._sst_dir, exist_ok=True)
        self._load_manifest()
        self._cleanup_orphan_files()

    def _load_manifest(self):
        if not os.path.exists(self._manifest_path):
            return
        with open(self._manifest_path, "r") as f:
            manifest = json.load(f)
        self._next_seq = manifest.get("next_seq", 1)
        self._next_txn_id = manifest.get("next_txn_id", 1)
        for entry in manifest.get("tables", []):
            meta = SSTableMeta(entry["seq"], entry["level"], entry["path"])
            if os.path.exists(meta.path):
                self._tables.append(meta)
                self._readers[meta.seq] = SSTableReader(meta.path)

    def _save_manifest(self):
        manifest = {
            "next_seq": self._next_seq,
            "next_txn_id": self._next_txn_id,
            "tables": [
                {"seq": t.seq, "level": t.level, "path": t.path}
                for t in self._tables
            ],
        }
        tmp = self._manifest_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(manifest, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._manifest_path)

    def _cleanup_orphan_files(self):
        active_paths = {t.path for t in self._tables}
        if not os.path.exists(self._sst_dir):
            return
        for fname in os.listdir(self._sst_dir):
            fpath = os.path.join(self._sst_dir, fname)
            if os.path.isfile(fpath) and fpath not in active_paths:
                try:
                    os.remove(fpath)
                except Exception:
                    pass

    def _cleanup_retired(self):
        now = time.monotonic()
        still_alive = []
        for retire_time, reader, path in self._retired_readers:
            if now - retire_time >= self.RETIRED_GRACE_SECONDS:
                try:
                    reader.close()
                except Exception:
                    pass
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass
            else:
                still_alive.append((retire_time, reader, path))
        self._retired_readers = still_alive

    def get_next_txn_id(self) -> int:
        with self._lock:
            txn_id = self._next_txn_id
            self._next_txn_id += 1
            self._save_manifest()
            return txn_id

    def flush_items(self, items: list[tuple[bytes, bytes]], level: int = 0) -> SSTableMeta:
        if not items:
            return None
        with self._lock:
            seq = self._next_seq
            self._next_seq += 1
        path = os.path.join(self._sst_dir, f"sst_{seq:06d}.dat")
        writer = SSTableWriter(path)
        for key, value in items:
            writer.write_entry(key, value)
        writer.finish()
        meta = SSTableMeta(seq, level, path)
        with self._lock:
            self._tables.insert(0, meta)
            self._readers[seq] = SSTableReader(path)
            self._save_manifest()
        return meta

    def flush_memtable(self, memtable: MemTable, level: int = 0) -> SSTableMeta:
        items = memtable.items_sorted()
        return self.flush_items(items, level)

    def get_table_readers(self, level: Optional[int] = None) -> list[SSTableReader]:
        with self._lock:
            result = []
            for meta in self._tables:
                if level is None or meta.level == level:
                    reader = self._readers.get(meta.seq)
                    if reader is not None:
                        result.append(reader)
            return result

    def get_tables_meta(self, level: Optional[int] = None) -> list[SSTableMeta]:
        with self._lock:
            if level is None:
                return list(self._tables)
            return [t for t in self._tables if t.level == level]

    def max_level(self) -> int:
        with self._lock:
            if not self._tables:
                return 0
            return max(t.level for t in self._tables)

    def replace_tables(self, old_seqs: list[int], new_meta: SSTableMeta):
        with self._lock:
            self._cleanup_retired()
            old_set = set(old_seqs)
            old_paths = {}
            for t in self._tables:
                if t.seq in old_set:
                    old_paths[t.seq] = t.path
            retired_entries = []
            for seq in old_set:
                reader = self._readers.pop(seq, None)
                old_path = old_paths.get(seq)
                if reader is not None:
                    retired_entries.append((time.monotonic(), reader, old_path or ""))
            self._retired_readers.extend(retired_entries)
            self._tables = [t for t in self._tables if t.seq not in old_set]
            self._tables.insert(0, new_meta)
            self._readers[new_meta.seq] = SSTableReader(new_meta.path)
            self._save_manifest()

    def close(self):
        with self._lock:
            self._cleanup_retired()
            for reader in self._readers.values():
                try:
                    reader.close()
                except Exception:
                    pass
            self._readers.clear()
            for _, reader, _ in self._retired_readers:
                try:
                    reader.close()
                except Exception:
                    pass
            self._retired_readers.clear()

    @property
    def table_count(self) -> int:
        with self._lock:
            return len(self._tables)
