import heapq
import threading
from typing import Optional

from kvengine.memtable import TOMBSTONE
from kvengine.sstable import SSTableWriter, SSTableReader
from kvengine.disk_manager import DiskManager, SSTableMeta


class Compactor:
    def __init__(
        self,
        disk_manager: DiskManager,
        compact_threshold: int = 4,
        level_multiplier: int = 4,
    ):
        self._dm = disk_manager
        self._compact_threshold = compact_threshold
        self._level_multiplier = level_multiplier
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._compact_lock = threading.Lock()

    def maybe_compact(self):
        with self._compact_lock:
            self._do_compact()

    def _do_compact(self):
        tables = self._dm.get_tables_meta(level=0)
        if len(tables) < self._compact_threshold:
            return

        tables_to_compact = tables[: self._compact_threshold]
        seqs = [t.seq for t in tables_to_compact]
        readers = []
        for meta in tables_to_compact:
            readers.append(SSTableReader(meta.path))

        max_existing_level = self._dm.max_level()
        is_bottommost = 0 >= max_existing_level
        merged = self._merge_readers(readers, drop_tombstones=is_bottommost)

        for r in readers:
            r.close()

        path, new_seq = self._build_sst(merged, level=1)

        new_meta = SSTableMeta(
            seq=new_seq,
            level=1,
            path=path,
        )
        self._dm.replace_tables(seqs, new_meta)

        self._check_higher_levels()

    def _merge_readers(
        self,
        readers: list[SSTableReader],
        drop_tombstones: bool = False,
    ) -> list[tuple[bytes, bytes]]:
        heap: list[tuple[bytes, int, int]] = []
        iters: list[list[tuple[bytes, bytes]]] = []
        for i, reader in enumerate(readers):
            items = reader.iter_all()
            iters.append(items)
            if items:
                heapq.heappush(heap, (items[0][0], i, 0))

        merged: dict[bytes, bytes] = {}
        while heap:
            key, reader_idx, item_idx = heapq.heappop(heap)
            val = iters[reader_idx][item_idx][1]
            if key not in merged:
                merged[key] = val
            next_idx = item_idx + 1
            if next_idx < len(iters[reader_idx]):
                heapq.heappush(heap, (iters[reader_idx][next_idx][0], reader_idx, next_idx))

        if drop_tombstones:
            result = [(k, v) for k, v in sorted(merged.items()) if v is not TOMBSTONE]
        else:
            result = [(k, v) for k, v in sorted(merged.items())]
        return result

    def _build_sst(self, items: list[tuple[bytes, bytes]], level: int) -> tuple[str, int]:
        import os

        sst_dir = os.path.join(self._dm._data_dir, "sst")
        with self._dm._lock:
            seq = self._dm._next_seq
            self._dm._next_seq += 1
        path = os.path.join(sst_dir, f"sst_{seq:06d}.dat")
        writer = SSTableWriter(path)
        for key, value in items:
            writer.write_entry(key, value)
        writer.finish()
        return path, seq

    def _check_higher_levels(self):
        level = 1
        while True:
            tables = self._dm.get_tables_meta(level=level)
            threshold = self._compact_threshold * (self._level_multiplier ** level)
            if len(tables) < threshold:
                break
            seqs = [t.seq for t in tables]
            readers = []
            for meta in tables:
                readers.append(SSTableReader(meta.path))
            max_existing_level = self._dm.max_level()
            is_bottommost = level >= max_existing_level
            merged = self._merge_readers(readers, drop_tombstones=is_bottommost)
            for r in readers:
                r.close()
            next_level = level + 1
            path, new_seq = self._build_sst(merged, level=next_level)
            new_meta = SSTableMeta(seq=new_seq, level=next_level, path=path)
            self._dm.replace_tables(seqs, new_meta)
            level = next_level

    def start_background(self):
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._background_loop, daemon=True)
        self._thread.start()

    def _background_loop(self):
        while not self._stop_event.is_set():
            try:
                with self._compact_lock:
                    self._do_compact()
            except Exception:
                pass
            self._stop_event.wait(timeout=2.0)

    def stop_background(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._running = False
