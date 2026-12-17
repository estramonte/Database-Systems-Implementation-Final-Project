"""Fixed-width byte-key encodings for the two B+ trees. Encoding as
sortable byte strings lets the tree compare keys with plain `bytes`
comparison instead of a type-aware comparator.

Composite key layout (25 bytes):
    media_type   u8                    [0:1]   (0 = image, 1 = audio)
    taxon_group  16-byte NUL-padded    [1:17]
    timestamp    biased i64, BE        [17:25]
The media-type prefix keeps each media type's entries in one contiguous
key range, so a FIND IMAGE range scan never visits audio entries.
"""

from mmdb.config import TAXON_GROUP_FIELD_WIDTH

_I64_BIAS = 1 << 63

OBJECT_ID_KEY_SIZE = 8
MEDIA_TYPE_KEY_SIZE = 1
TAXON_GROUP_TIMESTAMP_KEY_SIZE = MEDIA_TYPE_KEY_SIZE + TAXON_GROUP_FIELD_WIDTH + 8


def encode_object_id(object_id: int) -> bytes:
    return object_id.to_bytes(OBJECT_ID_KEY_SIZE, "big")


def decode_object_id(key: bytes) -> int:
    return int.from_bytes(key, "big")


def encode_timestamp(timestamp: int) -> bytes:
    return (timestamp + _I64_BIAS).to_bytes(8, "big")


def decode_timestamp(data: bytes) -> int:
    return int.from_bytes(data, "big") - _I64_BIAS


def encode_taxon_group(taxon_group: str) -> bytes:
    raw = taxon_group.encode("ascii", errors="replace")[:TAXON_GROUP_FIELD_WIDTH]
    return raw.ljust(TAXON_GROUP_FIELD_WIDTH, b"\x00")


def encode_media_type(media_type: int) -> bytes:
    return media_type.to_bytes(MEDIA_TYPE_KEY_SIZE, "big")


def encode_taxon_group_timestamp(media_type: int, taxon_group: str, timestamp: int) -> bytes:
    return encode_media_type(media_type) + encode_taxon_group(taxon_group) + encode_timestamp(timestamp)


def taxon_group_prefix_range(media_type: int, taxon_group: str) -> tuple[bytes, bytes]:
    """[low, high] key bounds that select every entry for one
    (media_type, taxon_group) pair, across all timestamps."""
    prefix = encode_media_type(media_type) + encode_taxon_group(taxon_group)
    return prefix + b"\x00" * 8, prefix + b"\xff" * 8
