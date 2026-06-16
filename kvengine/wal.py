import struct
import os
import threading

WAL_RECORD_FORMAT = "!BI"
WAL_HEADER_SIZE = struct.calcsize(WAL_RECORD_FORMAT)

OP_PUT = 1
OP_DELETE = 2


class WalRecord:
    __slots__ = ("op", "key", "value")

    def __init__(self, op: int, key: bytes, value: bytes):
        self.op = op
        self.key = key
        self.value = value

    def encode(self) -> bytes:
        key_len = len(self.key)
        val_len = len(self.value)
        header = struct.pack(WAL_RECORD_FORMAT, self.op, key_len + val_len + 4)
        key_len_bytes = struct.pack("!I", key_len)
        return header + key_len_bytes + self.key + self.value

    @staticmethod
    def decode(data: bytes, offset: int):
        if offset + WAL_HEADER_SIZE > len(data):
            return None, offset
        op, payload_len = struct.unpack(WAL_RECORD_FORMAT, data[offset : offset + WAL_HEADER_SIZE])
        if offset + WAL_HEADER_SIZE + payload_len > len(data):
            return None, offset
        payload = data[offset + WAL_HEADER_SIZE : offset + WAL_HEADER_SIZE + payload_len]
        key_len = struct.unpack("!I", payload[:4])[0]
        key = payload[4 : 4 + key_len]
        value = payload[4 + key_len :]
        rec = WalRecord(op, key, value)
        new_offset = offset + WAL_HEADER_SIZE + payload_len
        return rec, new_offset


class WAL:
    def __init__(self, path: str):
        self._path = path
        self._lock = threading.Lock()
        self._fd = open(path, "ab+")

    def append(self, op: int, key: bytes, value: bytes):
        rec = WalRecord(op, key, value)
        data = rec.encode()
        with self._lock:
            self._fd.write(data)
            self._fd.flush()
            os.fsync(self._fd.fileno())

    def recover(self) -> list:
        records = []
        if not os.path.exists(self._path):
            return records
        with open(self._path, "rb") as f:
            data = f.read()
        offset = 0
        while offset < len(data):
            rec, new_offset = WalRecord.decode(data, offset)
            if rec is None:
                break
            records.append(rec)
            offset = new_offset
        return records

    def close(self):
        with self._lock:
            self._fd.close()

    def reset(self):
        with self._lock:
            self._fd.close()
            self._fd = open(self._path, "wb+")
            self._fd.close()
            self._fd = open(self._path, "ab+")
