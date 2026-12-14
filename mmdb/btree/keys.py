"""Fixed-width byte-key encodings for the two B+ trees. Encoding as
sortable byte strings lets the tree compare keys with plain `bytes`
comparison instead of a type-aware comparator.
"""

from mmdb.config import CAMERA_FIELD_WIDTH

_I64_BIAS = 1 << 63

OBJECT_ID_KEY_SIZE = 8
CAMERA_TIMESTAMP_KEY_SIZE = CAMERA_FIELD_WIDTH + 8


def encode_object_id(object_id: int) -> bytes:
    return object_id.to_bytes(OBJECT_ID_KEY_SIZE, "big")


def decode_object_id(key: bytes) -> int:
    return int.from_bytes(key, "big")


def encode_timestamp(timestamp: int) -> bytes:
    return (timestamp + _I64_BIAS).to_bytes(8, "big")


def decode_timestamp(data: bytes) -> int:
    return int.from_bytes(data, "big") - _I64_BIAS


def encode_camera(camera: str) -> bytes:
    raw = camera.encode("ascii", errors="replace")[:CAMERA_FIELD_WIDTH]
    return raw.ljust(CAMERA_FIELD_WIDTH, b"\x00")


def encode_camera_timestamp(camera: str, timestamp: int) -> bytes:
    return encode_camera(camera) + encode_timestamp(timestamp)


def camera_prefix_range(camera: str) -> tuple[bytes, bytes]:
    """[low, high] key bounds that select every entry for one camera value,
    across all timestamps."""
    low = encode_camera(camera) + b"\x00" * 8
    high = encode_camera(camera) + b"\xff" * 8
    return low, high
