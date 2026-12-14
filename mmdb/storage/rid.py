"""Record id: a pointer to one slot in the catalog heap file."""

from typing import NamedTuple


class RID(NamedTuple):
    page_id: int
    slot: int

    def encode(self) -> bytes:
        return self.page_id.to_bytes(4, "big") + self.slot.to_bytes(2, "big")

    @staticmethod
    def decode(data: bytes) -> "RID":
        return RID(int.from_bytes(data[0:4], "big"), int.from_bytes(data[4:6], "big"))


RID_SIZE = 6
