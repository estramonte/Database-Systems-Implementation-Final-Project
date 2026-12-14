"""An append-mostly heap file of 4KB slotted pages, accessed only through
the buffer pool."""

from mmdb.storage import page
from mmdb.storage.buffer_pool import BufferPool
from mmdb.storage.rid import RID


class HeapFile:
    def __init__(self, buffer_pool: BufferPool, file_key: str, path: str):
        self.bp = buffer_pool
        self.file_key = file_key
        self.bp.register_file(file_key, path)
        if self.bp.num_pages(file_key) == 0:
            self._insert_page_id = self._allocate_page()
        else:
            self._insert_page_id = self.bp.num_pages(file_key) - 1

    def _allocate_page(self) -> int:
        page_id = self.bp.allocate_page(self.file_key)
        buf = self.bp.get_page(self.file_key, page_id, for_write=True)
        page.init_page(buf)
        return page_id

    def insert(self, record: bytes) -> RID:
        buf = self.bp.get_page(self.file_key, self._insert_page_id, for_write=True)
        if not page.can_fit(buf, len(record)):
            self._insert_page_id = self._allocate_page()
            buf = self.bp.get_page(self.file_key, self._insert_page_id, for_write=True)
        slot = page.insert_record(buf, record)
        return RID(self._insert_page_id, slot)

    def get(self, rid: RID) -> bytes | None:
        buf = self.bp.get_page(self.file_key, rid.page_id)
        return page.get_record(buf, rid.slot)

    def patch_bytes(self, rid: RID, rel_offset: int, data: bytes) -> None:
        buf = self.bp.get_page(self.file_key, rid.page_id, for_write=True)
        page.patch_record_bytes(buf, rid.slot, rel_offset, data)

    def scan(self):
        """Yield (RID, record_bytes) for every live record, in page order."""
        for page_id in range(self.bp.num_pages(self.file_key)):
            buf = self.bp.get_page(self.file_key, page_id)
            for slot, record in page.iter_records(buf):
                yield RID(page_id, slot), record
