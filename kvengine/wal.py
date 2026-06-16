import struct
import os
import threading
from typing import Optional

WAL_HEADER_FORMAT = "!BQI"
WAL_HEADER_SIZE = struct.calcsize(WAL_HEADER_FORMAT)

OP_PUT = 1
OP_DELETE = 2
OP_BEGIN = 3
OP_COMMIT = 4
OP_ABORT = 5

TXN_ID_NONE = 0


class WalRecord:
    __slots__ = ("op", "txn_id", "key", "value")

    def __init__(
        self,
        op: int,
        txn_id_or_key,
        key_or_value: bytes = b"",
        value: bytes = b"",
    ):
        self.op = op
        if isinstance(txn_id_or_key, int):
            self.txn_id = txn_id_or_key
            self.key = key_or_value
            self.value = value
        else:
            self.txn_id = TXN_ID_NONE
            self.key = txn_id_or_key
            self.value = key_or_value

    def encode(self) -> bytes:
        return _encode_record(self)

    @staticmethod
    def decode(data: bytes, offset: int):
        return _decode_record(data, offset)


def _encode_record(rec: WalRecord) -> bytes:
    if rec.op == OP_PUT:
        key_len = len(rec.key)
        val_len = len(rec.value)
        payload = struct.pack("!II", key_len, val_len) + rec.key + rec.value
    elif rec.op == OP_DELETE:
        key_len = len(rec.key)
        payload = struct.pack("!I", key_len) + rec.key
    else:
        payload = b""
    header = struct.pack(WAL_HEADER_FORMAT, rec.op, rec.txn_id, len(payload))
    return header + payload


def _decode_record(data: bytes, offset: int):
    if offset + WAL_HEADER_SIZE > len(data):
        return None, offset
    op, txn_id, payload_len = struct.unpack(
        WAL_HEADER_FORMAT, data[offset : offset + WAL_HEADER_SIZE]
    )
    if offset + WAL_HEADER_SIZE + payload_len > len(data):
        return None, offset
    payload_start = offset + WAL_HEADER_SIZE
    payload = data[payload_start : payload_start + payload_len]

    if op == OP_PUT:
        if len(payload) < 8:
            return None, offset
        key_len, val_len = struct.unpack("!II", payload[:8])
        if 8 + key_len + val_len > len(payload):
            return None, offset
        key = payload[8 : 8 + key_len]
        value = payload[8 + key_len : 8 + key_len + val_len]
        rec = WalRecord(op, txn_id, key, value)
    elif op == OP_DELETE:
        if len(payload) < 4:
            return None, offset
        key_len = struct.unpack("!I", payload[:4])[0]
        if 4 + key_len > len(payload):
            return None, offset
        key = payload[4 : 4 + key_len]
        rec = WalRecord(op, txn_id, key, b"")
    elif op in (OP_BEGIN, OP_COMMIT, OP_ABORT):
        rec = WalRecord(op, txn_id, b"", b"")
    else:
        return None, offset

    new_offset = payload_start + payload_len
    return rec, new_offset


class WAL:
    def __init__(self, path: str):
        self._path = path
        self._lock = threading.Lock()
        self._fd = open(path, "ab+")

    def _write_and_sync(self, data: bytes):
        with self._lock:
            self._fd.write(data)
            self._fd.flush()
            os.fsync(self._fd.fileno())

    def append_put(self, key: bytes, value: bytes, txn_id: int = TXN_ID_NONE):
        rec = WalRecord(OP_PUT, txn_id, key, value)
        self._write_and_sync(_encode_record(rec))

    def append_delete(self, key: bytes, txn_id: int = TXN_ID_NONE):
        rec = WalRecord(OP_DELETE, txn_id, key, b"")
        self._write_and_sync(_encode_record(rec))

    def append_begin(self, txn_id: int):
        rec = WalRecord(OP_BEGIN, txn_id)
        self._write_and_sync(_encode_record(rec))

    def append_commit(self, txn_id: int):
        rec = WalRecord(OP_COMMIT, txn_id)
        self._write_and_sync(_encode_record(rec))

    def append_abort(self, txn_id: int):
        rec = WalRecord(OP_ABORT, txn_id)
        self._write_and_sync(_encode_record(rec))

    def append(self, op: int, key: bytes, value: bytes):
        if op == OP_PUT:
            self.append_put(key, value)
        elif op == OP_DELETE:
            self.append_delete(key)

    def recover(self) -> list:
        records = []
        if not os.path.exists(self._path):
            return records
        with open(self._path, "rb") as f:
            data = f.read()
        offset = 0
        while offset < len(data):
            rec, new_offset = _decode_record(data, offset)
            if rec is None:
                break
            records.append(rec)
            offset = new_offset
        return records

    def recover_committed(self) -> list:
        all_records = self.recover()
        committed: set[int] = set()
        open_txns: set[int] = set()

        for rec in all_records:
            if rec.op == OP_BEGIN:
                open_txns.add(rec.txn_id)
            elif rec.op == OP_COMMIT:
                committed.add(rec.txn_id)
                open_txns.discard(rec.txn_id)
            elif rec.op == OP_ABORT:
                open_txns.discard(rec.txn_id)

        result = []
        for rec in all_records:
            if rec.op in (OP_PUT, OP_DELETE):
                if rec.txn_id == TXN_ID_NONE:
                    result.append(rec)
                elif rec.txn_id in committed:
                    result.append(rec)
        return result

    def truncate_to_committed(self):
        committed = self.recover_committed()
        with self._lock:
            self._fd.close()
            with open(self._path, "wb") as f:
                for rec in committed:
                    if rec.op == OP_PUT:
                        f.write(_encode_record(WalRecord(OP_PUT, TXN_ID_NONE, rec.key, rec.value)))
                    elif rec.op == OP_DELETE:
                        f.write(_encode_record(WalRecord(OP_DELETE, TXN_ID_NONE, rec.key)))
                f.flush()
                os.fsync(f.fileno())
            self._fd = open(self._path, "ab+")

    def close(self):
        with self._lock:
            self._fd.close()

    def reset(self):
        with self._lock:
            self._fd.close()
            self._fd = open(self._path, "wb+")
            self._fd.close()
            self._fd = open(self._path, "ab+")
