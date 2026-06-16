from typing import Optional

from kvengine.memtable import MemTable, FrozenMemTable, TOMBSTONE
from kvengine.sstable import SSTableReader


class ReadMerge:
    @staticmethod
    def get(
        key: bytes,
        active_memtable: MemTable,
        frozen_memtables: list[FrozenMemTable],
        sst_readers: list[SSTableReader],
    ) -> Optional[bytes]:
        val = active_memtable.get(key)
        if val is not None:
            if val is TOMBSTONE:
                return None
            return val

        for frozen in frozen_memtables:
            val = frozen.get(key)
            if val is not None:
                if val is TOMBSTONE:
                    return None
                return val

        for reader in sst_readers:
            val = reader.get(key)
            if val is not None:
                if val is TOMBSTONE:
                    return None
                return val

        return None

    @staticmethod
    def scan_all(
        active_memtable: MemTable,
        frozen_memtables: list[FrozenMemTable],
        sst_readers: list[SSTableReader],
    ) -> list[tuple[bytes, bytes]]:
        merged: dict[bytes, bytes] = {}

        for reader in reversed(sst_readers):
            for key, value in reader.iter_all():
                merged[key] = value

        for frozen in reversed(frozen_memtables):
            for key, value in frozen.items():
                merged[key] = value

        for key, value in active_memtable.items_sorted():
            merged[key] = value

        result = []
        for key in sorted(merged.keys()):
            val = merged[key]
            if val is not TOMBSTONE:
                result.append((key, val))
        return result
