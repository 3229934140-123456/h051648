import os
import json
import threading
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
    def __init__(self, data_dir: str):
        self._data_dir = data_dir
        self._sst_dir = os.path.join(data_dir, "sst")
        self._manifest_path = os.path.join(data_dir, "manifest.json")
        self._lock = threading.Lock()
        self._next_seq = 1
        self._tables: list[SSTableMeta] = []
        self._readers: dict[int, SSTableReader] = {}
        os.makedirs(self._sst_dir, exist_ok=True)
        self._load_manifest()

    def _load_manifest(self):
        if not os.path.exists(self._manifest_path):
            return
        with open(self._manifest_path, "r") as f:
            manifest = json.load(f)
        self._next_seq = manifest.get("next_seq", 1)
        for entry in manifest.get("tables", []):
            meta = SSTableMeta(entry["seq"], entry["level"], entry["path"])
            self._tables.append(meta)
            self._readers[meta.seq] = SSTableReader(meta.path)

    def _save_manifest(self):
        manifest = {
            "next_seq": self._next_seq,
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

    def replace_tables(self, old_seqs: list[int], new_meta: SSTableMeta):
        with self._lock:
            old_set = set(old_seqs)
            old_paths = {}
            for t in self._tables:
                if t.seq in old_set:
                    old_paths[t.seq] = t.path
            for seq in old_set:
                reader = self._readers.pop(seq, None)
                if reader is not None:
                    try:
                        reader.close()
                    except Exception:
                        pass
                old_path = old_paths.get(seq)
                if old_path and os.path.exists(old_path):
                    try:
                        os.remove(old_path)
                    except Exception:
                        pass
            self._tables = [t for t in self._tables if t.seq not in old_set]
            self._tables.insert(0, new_meta)
            self._readers[new_meta.seq] = SSTableReader(new_meta.path)
            self._save_manifest()

    def close(self):
        with self._lock:
            for reader in self._readers.values():
                try:
                    reader.close()
                except Exception:
                    pass
            self._readers.clear()

    @property
    def table_count(self) -> int:
        with self._lock:
            return len(self._tables)
