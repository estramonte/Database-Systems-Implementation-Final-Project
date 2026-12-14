"""Slotted page layout used by the catalog heap file.

    +----------+----------------------------+------------------+
    | header   | record data (grows right)  | slot dir (grows  |
    | 4 bytes  |                            | left, from end)  |
    +----------+----------------------------+------------------+

Header: num_slots (u16 BE), free_space_offset (u16 BE) -- the offset one
past the end of the last-written record, i.e. where the next record's bytes
would start.

Each slot directory entry (4 bytes, growing backward from the end of the
page): record_offset (u16 BE), record_length (u16 BE). A length of 0 marks
a tombstoned slot. Slots are never physically compacted or reused -- see
DECISIONS.md ("no in-page compaction") -- so a page's free space only ever
shrinks.
"""

from mmdb.config import PAGE_SIZE

HEADER_SIZE = 4
SLOT_SIZE = 4


def init_page(buf: bytearray) -> None:
    _set_u16(buf, 0, 0)  # num_slots
    _set_u16(buf, 2, HEADER_SIZE)  # free_space_offset


def num_slots(buf: bytearray) -> int:
    return _get_u16(buf, 0)


def _free_space_offset(buf: bytearray) -> int:
    return _get_u16(buf, 2)


def _slot_dir_start(buf: bytearray) -> int:
    return PAGE_SIZE - SLOT_SIZE * num_slots(buf)


def free_space(buf: bytearray) -> int:
    return _slot_dir_start(buf) - _free_space_offset(buf)


def can_fit(buf: bytearray, record_len: int) -> bool:
    return free_space(buf) >= record_len + SLOT_SIZE


def insert_record(buf: bytearray, record: bytes) -> int:
    if not can_fit(buf, len(record)):
        raise ValueError("page has insufficient free space")
    offset = _free_space_offset(buf)
    buf[offset:offset + len(record)] = record
    slot = num_slots(buf)
    _write_slot_entry(buf, slot, offset, len(record))
    _set_u16(buf, 0, slot + 1)
    _set_u16(buf, 2, offset + len(record))
    return slot


def get_record(buf: bytearray, slot: int) -> bytes | None:
    offset, length = _read_slot_entry(buf, slot)
    if length == 0:
        return None
    return bytes(buf[offset:offset + length])


def delete_record(buf: bytearray, slot: int) -> None:
    offset, _ = _read_slot_entry(buf, slot)
    _write_slot_entry(buf, slot, offset, 0)


def patch_record_bytes(buf: bytearray, slot: int, rel_offset: int, data: bytes) -> None:
    """Overwrite `data` at `rel_offset` within an existing (same-length)
    record, without touching the rest of the slot. Used for the catalog's
    one-byte `deleted` flag flip."""
    offset, length = _read_slot_entry(buf, slot)
    assert length > 0 and rel_offset + len(data) <= length
    buf[offset + rel_offset:offset + rel_offset + len(data)] = data


def iter_records(buf: bytearray):
    """Yield (slot, record_bytes) for every live (non-tombstoned) slot."""
    for slot in range(num_slots(buf)):
        offset, length = _read_slot_entry(buf, slot)
        if length > 0:
            yield slot, bytes(buf[offset:offset + length])


def _write_slot_entry(buf: bytearray, slot: int, offset: int, length: int) -> None:
    pos = PAGE_SIZE - SLOT_SIZE * (slot + 1)
    _set_u16(buf, pos, offset)
    _set_u16(buf, pos + 2, length)


def _read_slot_entry(buf: bytearray, slot: int) -> tuple[int, int]:
    pos = PAGE_SIZE - SLOT_SIZE * (slot + 1)
    return _get_u16(buf, pos), _get_u16(buf, pos + 2)


def _set_u16(buf: bytearray, pos: int, value: int) -> None:
    buf[pos:pos + 2] = value.to_bytes(2, "big")


def _get_u16(buf: bytearray, pos: int) -> int:
    return int.from_bytes(buf[pos:pos + 2], "big")
