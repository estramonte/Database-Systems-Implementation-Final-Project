"""The catalog record format: a fixed-width header (so the `deleted` flag
can be flipped with a single in-place byte patch) followed by two
variable-length fields (physical_location, metadata).

Offsets within the fixed header:
    object_id     u64 BE   [0:8]
    media_type    u8       [8:9]
    deleted       u8       [9:10]   <- patched in place by DELETE
    reserved      u8       [10:11]  (always 0; kept so the header layout is unchanged)
    size          u64 BE   [11:19]
    timestamp     i64 BE   [19:27]  (epoch seconds; stored unsigned, see note)
    vector_slot   i64 BE   [27:35]  (-1 if the object has no embedding)
"""

import json
from dataclasses import dataclass, field

HEADER_SIZE = 35
DELETED_OFFSET = 9

_I64_BIAS = 1 << 63  # map signed range onto unsigned encoding


def _put_u64(value: int) -> bytes:
    return value.to_bytes(8, "big")


def _get_u64(buf: bytes, offset: int) -> int:
    return int.from_bytes(buf[offset:offset + 8], "big")


def _put_i64(value: int) -> bytes:
    return (value + _I64_BIAS).to_bytes(8, "big")


def _get_i64(buf: bytes, offset: int) -> int:
    return int.from_bytes(buf[offset:offset + 8], "big") - _I64_BIAS


@dataclass
class CatalogRecord:
    object_id: int
    media_type: int
    physical_location: str
    size: int
    timestamp: int
    vector_slot: int
    metadata: dict = field(default_factory=dict)
    deleted: bool = False
    reserved: bool = False

    def serialize(self) -> bytes:
        loc_bytes = self.physical_location.encode("utf-8")
        meta_bytes = json.dumps(self.metadata, separators=(",", ":")).encode("utf-8")
        out = bytearray(HEADER_SIZE)
        out[0:8] = _put_u64(self.object_id)
        out[8] = self.media_type
        out[9] = 1 if self.deleted else 0
        out[10] = 1 if self.reserved else 0
        out[11:19] = _put_u64(self.size)
        out[19:27] = _put_i64(self.timestamp)
        out[27:35] = _put_i64(self.vector_slot)
        out += len(loc_bytes).to_bytes(2, "big") + loc_bytes
        out += len(meta_bytes).to_bytes(2, "big") + meta_bytes
        return bytes(out)

    @staticmethod
    def deserialize(buf: bytes) -> "CatalogRecord":
        object_id = _get_u64(buf, 0)
        media_type = buf[8]
        deleted = bool(buf[9])
        reserved = bool(buf[10])
        size = _get_u64(buf, 11)
        timestamp = _get_i64(buf, 19)
        vector_slot = _get_i64(buf, 27)
        pos = HEADER_SIZE
        loc_len = int.from_bytes(buf[pos:pos + 2], "big")
        pos += 2
        physical_location = buf[pos:pos + loc_len].decode("utf-8")
        pos += loc_len
        meta_len = int.from_bytes(buf[pos:pos + 2], "big")
        pos += 2
        metadata = json.loads(buf[pos:pos + meta_len].decode("utf-8"))
        return CatalogRecord(
            object_id=object_id,
            media_type=media_type,
            physical_location=physical_location,
            size=size,
            timestamp=timestamp,
            vector_slot=vector_slot,
            metadata=metadata,
            deleted=deleted,
            reserved=reserved,
        )
