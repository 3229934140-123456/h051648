import os
import shutil
import tempfile
import pytest

from kvengine.engine import KVEngine
from kvengine.wal import WAL, WalRecord, OP_PUT, OP_DELETE
from kvengine.memtable import MemTable, FrozenMemTable, TOMBSTONE
from kvengine.sstable import SSTableWriter, SSTableReader
from kvengine.disk_manager import DiskManager
from kvengine.read_merge import ReadMerge
from kvengine.compactor import Compactor


@pytest.fixture
def tmpdir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


class TestWAL:
    def test_append_and_recover(self, tmpdir):
        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        wal.append(OP_PUT, b"key1", b"val1")
        wal.append(OP_PUT, b"key2", b"val2")
        wal.append(OP_DELETE, b"key3", b"")
        wal.close()

        wal2 = WAL(path)
        records = wal2.recover()
        wal2.close()

        assert len(records) == 3
        assert records[0].op == OP_PUT
        assert records[0].key == b"key1"
        assert records[0].value == b"val1"
        assert records[1].op == OP_PUT
        assert records[1].key == b"key2"
        assert records[2].op == OP_DELETE
        assert records[2].key == b"key3"

    def test_empty_wal_recover(self, tmpdir):
        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        records = wal.recover()
        wal.close()
        assert records == []

    def test_reset_clears_wal(self, tmpdir):
        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        wal.append(OP_PUT, b"k", b"v")
        wal.reset()
        records = wal.recover()
        wal.close()
        assert records == []

    def test_truncated_wal_ignores_partial(self, tmpdir):
        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        wal.append(OP_PUT, b"key1", b"val1")
        wal.close()

        with open(path, "ab") as f:
            f.write(b"\x00\x01")

        wal2 = WAL(path)
        records = wal2.recover()
        wal2.close()
        assert len(records) == 1


class TestMemTable:
    def test_put_and_get(self):
        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"val1")
        mt.put(b"key2", b"val2")
        assert mt.get(b"key1") == b"val1"
        assert mt.get(b"key2") == b"val2"
        assert mt.get(b"key3") is None

    def test_overwrite(self):
        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"val1")
        mt.put(b"key1", b"val2")
        assert mt.get(b"key1") == b"val2"

    def test_delete(self):
        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"val1")
        mt.delete(b"key1")
        result = mt.get(b"key1")
        assert result is TOMBSTONE

    def test_is_full(self):
        mt = MemTable(max_size=6)
        mt.put(b"k1", b"v1")
        assert not mt.is_full()
        mt.put(b"k2", b"v2")
        assert mt.is_full()

    def test_items_sorted(self):
        mt = MemTable(max_size=1024)
        mt.put(b"c", b"3")
        mt.put(b"a", b"1")
        mt.put(b"b", b"2")
        items = mt.items_sorted()
        assert items == [(b"a", b"1"), (b"b", b"2"), (b"c", b"3")]


class TestFrozenMemTable:
    def test_get_existing(self):
        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"val1")
        mt.put(b"key2", b"val2")
        frozen = FrozenMemTable(mt)
        assert frozen.get(b"key1") == b"val1"
        assert frozen.get(b"key2") == b"val2"

    def test_get_tombstone(self):
        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"val1")
        mt.delete(b"key1")
        frozen = FrozenMemTable(mt)
        assert frozen.get(b"key1") is TOMBSTONE

    def test_get_missing(self):
        mt = MemTable(max_size=1024)
        frozen = FrozenMemTable(mt)
        assert frozen.get(b"key1") is None


class TestSSTable:
    def test_write_and_read(self, tmpdir):
        path = os.path.join(tmpdir, "test.sst")
        writer = SSTableWriter(path)
        entries = [(b"key1", b"val1"), (b"key2", b"val2"), (b"key3", b"val3")]
        for k, v in entries:
            writer.write_entry(k, v)
        writer.finish()

        reader = SSTableReader(path)
        assert reader.get(b"key1") == b"val1"
        assert reader.get(b"key2") == b"val2"
        assert reader.get(b"key3") == b"val3"
        assert reader.get(b"key4") is None
        reader.close()

    def test_tombstone(self, tmpdir):
        path = os.path.join(tmpdir, "tombstone.sst")
        writer = SSTableWriter(path)
        writer.write_entry(b"key1", TOMBSTONE)
        writer.finish()

        reader = SSTableReader(path)
        assert reader.get(b"key1") is TOMBSTONE
        reader.close()

    def test_iter_all(self, tmpdir):
        path = os.path.join(tmpdir, "iter.sst")
        writer = SSTableWriter(path)
        entries = [(b"a", b"1"), (b"b", b"2"), (b"c", b"3")]
        for k, v in entries:
            writer.write_entry(k, v)
        writer.finish()

        reader = SSTableReader(path)
        all_items = reader.iter_all()
        assert all_items == entries
        reader.close()

    def test_empty_sstable(self, tmpdir):
        path = os.path.join(tmpdir, "empty.sst")
        writer = SSTableWriter(path)
        writer.write_entry(b"k", b"v")
        writer.finish()

        reader = SSTableReader(path)
        assert reader.get(b"nonexistent") is None
        reader.close()


class TestDiskManager:
    def test_flush_and_read(self, tmpdir):
        dm = DiskManager(tmpdir)
        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"val1")
        mt.put(b"key2", b"val2")
        dm.flush_memtable(mt, level=0)

        readers = dm.get_table_readers()
        assert len(readers) == 1
        assert readers[0].get(b"key1") == b"val1"
        dm.close()

    def test_manifest_persistence(self, tmpdir):
        dm = DiskManager(tmpdir)
        mt = MemTable(max_size=1024)
        mt.put(b"k", b"v")
        dm.flush_memtable(mt, level=0)
        dm.close()

        dm2 = DiskManager(tmpdir)
        readers = dm2.get_table_readers()
        assert len(readers) == 1
        assert readers[0].get(b"k") == b"v"
        dm2.close()


class TestReadMerge:
    def test_merge_priority(self):
        active = MemTable(max_size=1024)
        active.put(b"key1", b"new_val")

        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"old_val")
        mt.put(b"key2", b"val2")
        frozen = FrozenMemTable(mt)

        result = ReadMerge.get(b"key1", active, [frozen], [])
        assert result == b"new_val"

        result = ReadMerge.get(b"key2", active, [frozen], [])
        assert result == b"val2"

    def test_tombstone_hides_old(self):
        active = MemTable(max_size=1024)
        active.delete(b"key1")

        mt = MemTable(max_size=1024)
        mt.put(b"key1", b"old_val")
        frozen = FrozenMemTable(mt)

        result = ReadMerge.get(b"key1", active, [frozen], [])
        assert result is None

    def test_scan_all(self):
        active = MemTable(max_size=1024)
        active.put(b"a", b"1")
        active.put(b"c", b"3")

        mt = MemTable(max_size=1024)
        mt.put(b"b", b"2")
        frozen = FrozenMemTable(mt)

        result = ReadMerge.scan_all(active, [frozen], [])
        assert result == [(b"a", b"1"), (b"b", b"2"), (b"c", b"3")]


class TestKVEngine:
    def test_basic_put_get(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=1024, background_compact=False) as engine:
            engine.put(b"key1", b"val1")
            engine.put(b"key2", b"val2")
            assert engine.get(b"key1") == b"val1"
            assert engine.get(b"key2") == b"val2"
            assert engine.get(b"key3") is None

    def test_overwrite(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=1024, background_compact=False) as engine:
            engine.put(b"key1", b"val1")
            engine.put(b"key1", b"val2")
            assert engine.get(b"key1") == b"val2"

    def test_delete(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=1024, background_compact=False) as engine:
            engine.put(b"key1", b"val1")
            engine.delete(b"key1")
            assert engine.get(b"key1") is None

    def test_memtable_flush_to_disk(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        for i in range(50):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())

        for i in range(50):
            val = engine.get(f"key_{i:04d}".encode())
            assert val == f"val_{i}".encode(), f"Failed for key_{i:04d}"

        assert engine.table_count > 0
        engine.close()

    def test_crash_recovery(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=1024, background_compact=False)
        engine.put(b"key1", b"val1")
        engine.put(b"key2", b"val2")
        engine._wal.close()
        engine._disk_manager.close()

        engine2 = KVEngine(tmpdir, memtable_size=1024, background_compact=False)
        assert engine2.get(b"key1") == b"val1"
        assert engine2.get(b"key2") == b"val2"
        engine2.close()

    def test_crash_recovery_with_flush(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        for i in range(30):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())
        engine._wal.close()
        engine._disk_manager.close()

        engine2 = KVEngine(tmpdir, memtable_size=1024, background_compact=False)
        for i in range(30):
            val = engine2.get(f"key_{i:04d}".encode())
            assert val == f"val_{i}".encode(), f"Failed for key_{i:04d}"
        engine2.close()

    def test_scan(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=1024, background_compact=False) as engine:
            engine.put(b"c", b"3")
            engine.put(b"a", b"1")
            engine.put(b"b", b"2")
            result = engine.scan()
            assert result == [(b"a", b"1"), (b"b", b"2"), (b"c", b"3")]

    def test_persistent_data_across_reopens(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        for i in range(20):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())
        engine.close()

        engine2 = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        for i in range(20):
            val = engine2.get(f"key_{i:04d}".encode())
            assert val == f"val_{i}".encode(), f"Failed for key_{i:04d}"
        engine2.close()


class TestCompaction:
    def test_compaction_removes_tombstones(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, compact_threshold=3, background_compact=False)
        for i in range(10):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())
        engine.delete(b"key_0000")
        engine.delete(b"key_0001")

        engine._compactor.maybe_compact()

        assert engine.get(b"key_0000") is None
        assert engine.get(b"key_0001") is None
        for i in range(2, 10):
            val = engine.get(f"key_{i:04d}".encode())
            assert val == f"val_{i}".encode(), f"Failed for key_{i:04d}"
        engine.close()

    def test_compaction_merges_overwrites(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, compact_threshold=3, background_compact=False)
        for i in range(10):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}_v1".encode())
        for i in range(10):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}_v2".encode())

        engine._compactor.maybe_compact()

        for i in range(10):
            val = engine.get(f"key_{i:04d}".encode())
            assert val == f"val_{i}_v2".encode(), f"Failed for key_{i:04d}"
        engine.close()

    def test_background_compaction(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, compact_threshold=3, background_compact=True)
        import time

        for i in range(100):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())

        time.sleep(1)

        for i in range(100):
            val = engine.get(f"key_{i:04d}".encode())
            assert val == f"val_{i}".encode(), f"Failed for key_{i:04d}"
        engine.close()


class TestConcurrentAccess:
    def test_concurrent_writes(self, tmpdir):
        import threading

        engine = KVEngine(tmpdir, memtable_size=4096, background_compact=True)
        errors = []

        def writer(start, count):
            try:
                for i in range(start, start + count):
                    engine.put(f"key_{i:06d}".encode(), f"val_{i}".encode())
            except Exception as e:
                errors.append(e)

        threads = []
        for t in range(4):
            th = threading.Thread(target=writer, args=(t * 25, 25))
            threads.append(th)
            th.start()

        for th in threads:
            th.join()

        assert len(errors) == 0, f"Errors: {errors}"

        for i in range(100):
            val = engine.get(f"key_{i:06d}".encode())
            assert val is not None, f"key_{i:06d} not found"

        engine.close()


class TestWalRecord:
    def test_encode_decode(self):
        rec = WalRecord(OP_PUT, b"hello", b"world")
        data = rec.encode()
        rec2, offset = WalRecord.decode(data, 0)
        assert rec2.op == OP_PUT
        assert rec2.key == b"hello"
        assert rec2.value == b"world"
        assert offset == len(data)

    def test_decode_at_offset(self):
        rec1 = WalRecord(OP_PUT, b"a", b"b")
        rec2 = WalRecord(OP_DELETE, b"c", b"")
        data = rec1.encode() + rec2.encode()
        r1, off = WalRecord.decode(data, 0)
        r2, off2 = WalRecord.decode(data, off)
        assert r1.key == b"a"
        assert r2.key == b"c"
        assert r2.op == OP_DELETE


class TestTransaction:
    def test_txn_put_and_commit(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=4096, background_compact=False) as engine:
            engine.put(b"existing", b"old_value")
            with engine.begin() as txn:
                txn.put(b"key_a", b"val_a")
                txn.put(b"key_b", b"val_b")
                txn.put(b"existing", b"new_value")
            assert engine.get(b"key_a") == b"val_a"
            assert engine.get(b"key_b") == b"val_b"
            assert engine.get(b"existing") == b"new_value"

    def test_txn_delete_and_commit(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=4096, background_compact=False) as engine:
            engine.put(b"keep", b"v")
            engine.put(b"remove", b"v")
            with engine.begin() as txn:
                txn.delete(b"remove")
            assert engine.get(b"keep") == b"v"
            assert engine.get(b"remove") is None

    def test_txn_rollback_discards_changes(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=4096, background_compact=False) as engine:
            engine.put(b"keep", b"v")
            txn = engine.begin()
            txn.put(b"ghost", b"should_not_appear")
            txn.delete(b"keep")
            txn.rollback()
            assert engine.get(b"keep") == b"v"
            assert engine.get(b"ghost") is None

    def test_txn_context_manager_exception_rolls_back(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=4096, background_compact=False) as engine:
            engine.put(b"keep", b"v")
            try:
                with engine.begin() as txn:
                    txn.put(b"ghost", b"nope")
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            assert engine.get(b"keep") == b"v"
            assert engine.get(b"ghost") is None

    def test_txn_sees_its_own_writes(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=4096, background_compact=False) as engine:
            with engine.begin() as txn:
                txn.put(b"x", b"1")
                assert txn.get(b"x") == b"1"
                txn.delete(b"x")
                assert txn.get(b"x") is None

    def test_txn_batch_atomicity(self, tmpdir):
        with KVEngine(tmpdir, memtable_size=64, background_compact=False) as engine:
            with engine.begin() as txn:
                for i in range(20):
                    txn.put(f"batch_{i:04d}".encode(), f"val_{i}".encode())
            for i in range(20):
                val = engine.get(f"batch_{i:04d}".encode())
                assert val == f"val_{i}".encode(), f"Missing batch_{i:04d}"


class TestTxnDurability:
    def test_committed_data_survives_reopen(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        with engine.begin() as txn:
            txn.put(b"persist_a", b"val_a")
            txn.put(b"persist_b", b"val_b")
        engine.close()

        engine2 = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        assert engine2.get(b"persist_a") == b"val_a"
        assert engine2.get(b"persist_b") == b"val_b"
        engine2.close()

    def test_committed_with_flush_survives_reopen(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        with engine.begin() as txn:
            for i in range(30):
                txn.put(f"flush_{i:04d}".encode(), f"val_{i}".encode())
        engine.close()

        engine2 = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        for i in range(30):
            val = engine2.get(f"flush_{i:04d}".encode())
            assert val == f"val_{i}".encode(), f"Missing flush_{i:04d}"
        engine2.close()

    def test_uncommitted_crash_not_visible(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        engine.put(b"committed", b"yes")

        txn = engine.begin()
        txn.put(b"secret", b"should_disappear")
        txn.put(b"another_secret", b"should_also_disappear")

        engine._wal.close()
        engine._disk_manager.close()

        engine2 = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        assert engine2.get(b"committed") == b"yes"
        assert engine2.get(b"secret") is None
        assert engine2.get(b"another_secret") is None
        engine2.close()

    def test_partial_txn_crash_not_visible(self, tmpdir):
        from kvengine.wal import OP_BEGIN, OP_PUT, TXN_ID_NONE

        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        wal.append_put(b"good_k", b"good_v")
        wal.append_begin(42)
        wal.append_put(b"bad_k1", b"bad_v1", txn_id=42)
        wal.append_put(b"bad_k2", b"bad_v2", txn_id=42)
        wal.close()

        engine = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        assert engine.get(b"good_k") == b"good_v"
        assert engine.get(b"bad_k1") is None
        assert engine.get(b"bad_k2") is None
        engine.close()

    def test_aborted_txn_not_visible_after_recover(self, tmpdir):
        from kvengine.wal import OP_BEGIN, OP_COMMIT, OP_ABORT

        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        wal.append_begin(1)
        wal.append_put(b"aborted_k", b"aborted_v", txn_id=1)
        wal.append_abort(1)
        wal.append_begin(2)
        wal.append_put(b"committed_k", b"committed_v", txn_id=2)
        wal.append_commit(2)
        wal.close()

        engine = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        assert engine.get(b"aborted_k") is None
        assert engine.get(b"committed_k") == b"committed_v"
        engine.close()


class TestConcurrentWithCompaction:
    def test_concurrent_rw_during_compaction(self, tmpdir):
        import threading
        import time

        engine = KVEngine(
            tmpdir,
            memtable_size=64,
            compact_threshold=3,
            background_compact=True,
        )
        errors = []
        stop = threading.Event()
        written_values = {}
        w_lock = threading.Lock()

        def writer(start, count):
            try:
                for i in range(start, start + count):
                    key = f"w{start}_{i:05d}".encode()
                    val = f"val_{i}".encode()
                    engine.put(key, val)
                    with w_lock:
                        written_values[key] = val
            except Exception as e:
                errors.append(("writer", e))

        def reader():
            try:
                end_time = time.time() + 3.0
                while time.time() < end_time and not stop.is_set():
                    with w_lock:
                        items = list(written_values.items())
                    for k, expected in items:
                        actual = engine.get(k)
                        if actual is not None and actual != expected:
                            errors.append(
                                f"reader mismatch: {k} expected {expected} got {actual}"
                            )
                    time.sleep(0.01)
            except Exception as e:
                errors.append(("reader", e))

        writer_threads = []
        for t in range(3):
            th = threading.Thread(target=writer, args=(t * 30, 30))
            writer_threads.append(th)
            th.start()

        reader_threads = []
        for t in range(2):
            th = threading.Thread(target=reader)
            reader_threads.append(th)
            th.start()

        for th in writer_threads:
            th.join()
        stop.set()
        for th in reader_threads:
            th.join(timeout=5.0)

        assert len(errors) == 0, f"Errors: {errors}"

        with w_lock:
            final_items = list(written_values.items())
        for k, v in final_items:
            actual = engine.get(k)
            assert actual == v, f"Final check failed: {k}"

        engine.close()

    def test_compaction_does_not_block_puts(self, tmpdir):
        import threading
        import time

        engine = KVEngine(
            tmpdir,
            memtable_size=64,
            compact_threshold=3,
            background_compact=True,
        )

        latencies = []

        def do_puts(n, tag):
            for i in range(n):
                t0 = time.time()
                engine.put(f"{tag}_{i:05d}".encode(), b"x" * 16)
                latencies.append(time.time() - t0)

        threads = [
            threading.Thread(target=do_puts, args=(40, "a")),
            threading.Thread(target=do_puts, args=(40, "b")),
            threading.Thread(target=do_puts, args=(40, "c")),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        slow_puts = [l for l in latencies if l > 0.5]
        assert len(slow_puts) < len(latencies) * 0.1, (
            f"Too many slow puts: {len(slow_puts)}/{len(latencies)}, "
            f"max={max(latencies):.3f}s"
        )

        engine.close()

    def test_txn_and_compaction_together(self, tmpdir):
        import threading
        import time

        engine = KVEngine(
            tmpdir,
            memtable_size=64,
            compact_threshold=3,
            background_compact=True,
        )

        errors = []

        def txn_writer():
            try:
                for batch in range(10):
                    with engine.begin() as txn:
                        for i in range(5):
                            txn.put(
                                f"txn_{batch}_{i:03d}".encode(),
                                f"v_{batch}_{i}".encode(),
                            )
            except Exception as e:
                errors.append(e)

        def plain_writer():
            try:
                for i in range(50):
                    engine.put(f"plain_{i:03d}".encode(), f"pv_{i}".encode())
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=txn_writer),
            threading.Thread(target=txn_writer),
            threading.Thread(target=plain_writer),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)

        assert len(errors) == 0, f"Errors: {errors}"

        for batch in range(10):
            for i in range(5):
                key = f"txn_{batch}_{i:03d}".encode()
                val = engine.get(key)
                assert val is not None, f"Missing txn key: {key}"
        for i in range(50):
            key = f"plain_{i:03d}".encode()
            val = engine.get(key)
            assert val is not None, f"Missing plain key: {key}"

        engine.close()


class TestWALTxnMarkers:
    def test_recover_committed_only(self, tmpdir):
        from kvengine.wal import WAL, OP_BEGIN, OP_COMMIT

        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        wal.append_begin(1)
        wal.append_put(b"a", b"1", txn_id=1)
        wal.append_commit(1)
        wal.append_begin(2)
        wal.append_put(b"b", b"2", txn_id=2)
        wal.close()

        records = wal.recover_committed()
        ops = [(r.op, r.key, r.value, r.txn_id) for r in records]
        assert (OP_PUT, b"a", b"1", 1) in ops
        assert not any(r[1] == b"b" for r in ops)


class TestWALTruncationSafety:
    def test_committed_txn_survives_interleaved_flush_crash(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        engine.put(b"bg1", b"v1")
        engine.put(b"bg2", b"v2")
        txn = engine.begin()
        txn.put(b"txn_key1", b"txn_val1")
        txn.put(b"txn_key2", b"txn_val2")
        for i in range(20):
            engine.put(f"fill_{i:04d}".encode(), b"x" * 10)
        txn.commit()
        engine._wal.close()
        engine._disk_manager.close()

        engine2 = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        assert engine2.get(b"txn_key1") == b"txn_val1"
        assert engine2.get(b"txn_key2") == b"txn_val2"
        assert engine2.get(b"bg1") == b"v1"
        engine2.close()

    def test_plain_put_flush_does_not_erase_committed_txn(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        txn = engine.begin()
        txn.put(b"secret_a", b"val_a")
        txn.commit()
        for i in range(20):
            engine.put(f"flood_{i:04d}".encode(), b"x" * 10)
        assert engine.get(b"secret_a") == b"val_a"
        engine._wal.close()
        engine._disk_manager.close()

        engine2 = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        assert engine2.get(b"secret_a") == b"val_a"
        engine2.close()

    def test_truncate_to_committed_keeps_committed_deletes_uncommitted(self, tmpdir):
        from kvengine.wal import WAL, OP_BEGIN, OP_COMMIT

        path = os.path.join(tmpdir, "wal.log")
        wal = WAL(path)
        wal.append_begin(1)
        wal.append_put(b"committed_k", b"committed_v", txn_id=1)
        wal.append_commit(1)
        wal.append_begin(2)
        wal.append_put(b"uncommitted_k", b"uncommitted_v", txn_id=2)
        wal.truncate_to_committed()
        wal.close()

        wal2 = WAL(path)
        records = wal2.recover_committed()
        wal2.close()
        assert any(r.key == b"committed_k" for r in records)
        assert not any(r.key == b"uncommitted_k" for r in records)


class TestTxnIDUniqueness:
    def test_txn_ids_never_repeat_across_restarts(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        txn1 = engine.begin()
        txn1.put(b"k1", b"v1")
        txn1.commit()
        engine.close()

        engine2 = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        txn2 = engine2.begin()
        assert txn2.txn_id > txn1.txn_id, f"txn_id repeated: {txn2.txn_id} <= {txn1.txn_id}"
        txn2.put(b"k2", b"v2")
        txn2.commit()
        engine2.close()

    def test_old_uncommitted_cannot_collide_with_new_committed(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        txn1 = engine.begin()
        txn1.put(b"ghost", b"should_not_appear")
        engine._wal.close()
        engine._disk_manager.close()

        engine2 = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        txn2 = engine2.begin()
        txn2.put(b"real", b"should_appear")
        txn2.commit()
        assert engine2.get(b"ghost") is None
        assert engine2.get(b"real") == b"should_appear"
        engine2.close()

    def test_multiple_crash_restart_cycles(self, tmpdir):
        for cycle in range(3):
            engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
            with engine.begin() as txn:
                txn.put(f"cycle_{cycle}".encode(), f"val_{cycle}".encode())
            for i in range(10):
                engine.put(f"fill_{cycle}_{i:04d}".encode(), b"x" * 10)
            engine._wal.close()
            engine._disk_manager.close()

        engine_final = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        for cycle in range(3):
            val = engine_final.get(f"cycle_{cycle}".encode())
            assert val == f"val_{cycle}".encode(), f"cycle_{cycle} missing"
        engine_final.close()


class TestReadDuringCompaction:
    def test_get_returns_consistent_result_during_compaction(self, tmpdir):
        import threading
        import time

        engine = KVEngine(
            tmpdir,
            memtable_size=64,
            compact_threshold=3,
            background_compact=True,
        )

        for i in range(50):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())

        errors = []
        stop = threading.Event()

        def reader():
            while not stop.is_set():
                for i in range(50):
                    val = engine.get(f"key_{i:04d}".encode())
                    if val is not None and val != f"val_{i}".encode():
                        errors.append(f"key_{i:04d} got {val}")
                time.sleep(0.001)

        threads = [threading.Thread(target=reader) for _ in range(3)]
        for t in threads:
            t.start()

        for i in range(50, 100):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())

        time.sleep(3.0)
        stop.set()
        for t in threads:
            t.join(timeout=5.0)

        assert len(errors) == 0, f"Read errors during compaction: {errors}"
        engine.close()

    def test_scan_returns_valid_data_during_compaction(self, tmpdir):
        import threading
        import time

        engine = KVEngine(
            tmpdir,
            memtable_size=64,
            compact_threshold=3,
            background_compact=True,
        )

        for i in range(30):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())

        errors = []
        stop = threading.Event()

        def scanner():
            while not stop.is_set():
                try:
                    items = engine.scan()
                    keys_seen = {k for k, v in items}
                    for i in range(30):
                        key = f"key_{i:04d}".encode()
                        if key in keys_seen:
                            val = dict(items).get(key)
                            if val is not None and val != f"val_{i}".encode():
                                errors.append(f"scan mismatch: {key} -> {val}")
                except Exception as e:
                    errors.append(f"scan exception: {e}")
                time.sleep(0.01)

        th = threading.Thread(target=scanner)
        th.start()

        for i in range(30, 80):
            engine.put(f"key_{i:04d}".encode(), f"val_{i}".encode())

        time.sleep(3.0)
        stop.set()
        th.join(timeout=5.0)

        assert len(errors) == 0, f"Scan errors during compaction: {errors}"
        engine.close()


class TestTxnCommitNoBlockOnCompaction:
    def test_txn_commit_latency_with_compaction(self, tmpdir):
        import threading
        import time

        engine = KVEngine(
            tmpdir,
            memtable_size=64,
            compact_threshold=3,
            background_compact=True,
        )

        for i in range(40):
            engine.put(f"warmup_{i:04d}".encode(), b"x" * 20)

        commit_times = []

        def txn_committer():
            for batch in range(5):
                t0 = time.time()
                with engine.begin() as txn:
                    for i in range(3):
                        txn.put(f"txn_{batch}_{i}".encode(), f"v_{batch}_{i}".encode())
                commit_times.append(time.time() - t0)

        def background_writer():
            for i in range(60):
                engine.put(f"bg_{i:04d}".encode(), b"y" * 20)

        threads = [
            threading.Thread(target=txn_committer),
            threading.Thread(target=background_writer),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)

        slow_commits = [t for t in commit_times if t > 1.0]
        assert len(slow_commits) == 0, f"Slow txn commits: {slow_commits}"

        for batch in range(5):
            for i in range(3):
                val = engine.get(f"txn_{batch}_{i}".encode())
                assert val == f"v_{batch}_{i}".encode()
        engine.close()

    def test_put_get_respond_during_heavy_compaction(self, tmpdir):
        import threading
        import time

        engine = KVEngine(
            tmpdir,
            memtable_size=64,
            compact_threshold=3,
            background_compact=True,
        )

        latencies = []
        stop = threading.Event()

        def writer():
            for i in range(200):
                t0 = time.time()
                engine.put(f"put_{i:05d}".encode(), b"x" * 16)
                latencies.append(time.time() - t0)
                if stop.is_set():
                    break

        def reader():
            while not stop.is_set():
                for i in range(50):
                    engine.get(f"put_{i:05d}".encode())
                time.sleep(0.001)

        w = threading.Thread(target=writer)
        r = threading.Thread(target=reader, daemon=True)
        w.start()
        r.start()
        w.join(timeout=30.0)
        stop.set()
        r.join(timeout=5.0)

        if latencies:
            slow = [l for l in latencies if l > 0.5]
            assert len(slow) < len(latencies) * 0.1, (
                f"Too many slow puts: {len(slow)}/{len(latencies)}, max={max(latencies):.3f}s"
            )
        engine.close()


class TestTombstoneNoResurrection:
    def test_deleted_key_stays_none_after_partial_compaction(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, compact_threshold=3, background_compact=False)
        engine.put(b"resurrect", b"old_val")
        engine.delete(b"resurrect")
        assert engine.get(b"resurrect") is None

        engine._compactor.maybe_compact()
        assert engine.get(b"resurrect") is None

        for i in range(20):
            engine.put(f"fill_{i:04d}".encode(), b"x" * 10)
        engine._compactor.maybe_compact()
        assert engine.get(b"resurrect") is None
        engine.close()

    def test_delete_survives_crash_and_recovery(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        engine.put(b"will_delete", b"initial")
        engine.delete(b"will_delete")
        assert engine.get(b"will_delete") is None
        engine._wal.close()
        engine._disk_manager.close()

        engine2 = KVEngine(tmpdir, memtable_size=4096, background_compact=False)
        assert engine2.get(b"will_delete") is None
        engine2._compactor.maybe_compact()
        assert engine2.get(b"will_delete") is None
        engine2.close()

    def test_delete_survives_multiple_compaction_rounds(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, compact_threshold=3, background_compact=False)
        engine.put(b"zombie", b"alive")
        engine.delete(b"zombie")

        for i in range(50):
            engine.put(f"data_{i:04d}".encode(), f"v{i}".encode())
        engine._compactor.maybe_compact()
        assert engine.get(b"zombie") is None

        for i in range(50, 100):
            engine.put(f"data_{i:04d}".encode(), f"v{i}".encode())
        engine._compactor.maybe_compact()
        assert engine.get(b"zombie") is None

        engine.close()

    def test_delete_then_write_many_then_restart(self, tmpdir):
        engine = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        engine.put(b"cycle", b"first")
        engine.delete(b"cycle")
        for i in range(30):
            engine.put(f"pad_{i:04d}".encode(), b"x" * 10)
        engine._compactor.maybe_compact()
        assert engine.get(b"cycle") is None
        engine.close()

        engine2 = KVEngine(tmpdir, memtable_size=64, background_compact=False)
        assert engine2.get(b"cycle") is None
        engine2._compactor.maybe_compact()
        assert engine2.get(b"cycle") is None
        engine2.close()
