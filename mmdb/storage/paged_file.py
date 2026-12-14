"""A disk file addressed in fixed-size pages. This is the only module that
does raw file I/O; the buffer pool is the only thing that talks to it."""

import os

from mmdb.config import PAGE_SIZE


class PagedFile:
    """One physical file on disk, read and written PAGE_SIZE bytes at a time.

    Page 0 is reserved for file-level metadata (e.g. a B+ tree's root page
    id). Callers that don't need that can simply never use page 0.
    """

    def __init__(self, path: str):
        self.path = path
        is_new = not os.path.exists(path)
        self._fh = open(path, "r+b" if not is_new else "w+b")
        if is_new:
            self._fh.flush()

    @property
    def num_pages(self) -> int:
        size = os.fstat(self._fh.fileno()).st_size
        return size // PAGE_SIZE

    def allocate_page(self) -> int:
        """Append one zero-filled page and return its page id."""
        page_id = self.num_pages
        self._fh.seek(page_id * PAGE_SIZE)
        self._fh.write(b"\x00" * PAGE_SIZE)
        self._fh.flush()
        return page_id

    def read_page(self, page_id: int) -> bytearray:
        self._fh.seek(page_id * PAGE_SIZE)
        data = self._fh.read(PAGE_SIZE)
        if len(data) < PAGE_SIZE:
            data = data + b"\x00" * (PAGE_SIZE - len(data))
        return bytearray(data)

    def write_page(self, page_id: int, data: bytes) -> None:
        assert len(data) == PAGE_SIZE
        self._fh.seek(page_id * PAGE_SIZE)
        self._fh.write(data)

    def flush(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()
