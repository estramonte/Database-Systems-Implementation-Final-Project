"""A small LRU buffer pool shared by the catalog heap file and both B+ trees.

Every page access in the system (heap or B+ tree) goes through
`BufferPool.get_page`, which is what lets the benchmark count logical page
requests and physical page reads/hits uniformly across access methods.
"""

from collections import OrderedDict

from mmdb.config import DEFAULT_BUFFER_POOL_CAPACITY, PAGE_SIZE
from mmdb.storage.paged_file import PagedFile


class _Frame:
    __slots__ = ("data", "dirty")

    def __init__(self, data: bytearray):
        self.data = data
        self.dirty = False


class BufferPool:
    def __init__(self, capacity: int = DEFAULT_BUFFER_POOL_CAPACITY):
        self.capacity = capacity
        self._files: dict[str, PagedFile] = {}
        self._frames: "OrderedDict[tuple[str, int], _Frame]" = OrderedDict()
        self.logical_requests = 0
        self.physical_reads = 0
        self.hits = 0

    # -- file registry ----------------------------------------------------
    def register_file(self, file_key: str, path: str) -> PagedFile:
        if file_key not in self._files:
            self._files[file_key] = PagedFile(path)
        return self._files[file_key]

    def allocate_page(self, file_key: str) -> int:
        return self._files[file_key].allocate_page()

    def num_pages(self, file_key: str) -> int:
        return self._files[file_key].num_pages

    # -- page access --------------------------------------------------------
    def get_page(self, file_key: str, page_id: int, for_write: bool = False) -> bytearray:
        self.logical_requests += 1
        key = (file_key, page_id)
        frame = self._frames.get(key)
        if frame is not None:
            self.hits += 1
            self._frames.move_to_end(key)
        else:
            self.physical_reads += 1
            data = self._files[file_key].read_page(page_id)
            frame = _Frame(data)
            self._frames[key] = frame
            self._evict_if_needed()
        if for_write:
            frame.dirty = True
        return frame.data

    def mark_dirty(self, file_key: str, page_id: int) -> None:
        frame = self._frames.get((file_key, page_id))
        if frame is not None:
            frame.dirty = True

    def _evict_if_needed(self) -> None:
        while len(self._frames) > self.capacity:
            (file_key, page_id), frame = self._frames.popitem(last=False)
            if frame.dirty:
                self._files[file_key].write_page(page_id, bytes(frame.data))

    def flush_all(self) -> None:
        for (file_key, page_id), frame in self._frames.items():
            if frame.dirty:
                self._files[file_key].write_page(page_id, bytes(frame.data))
                frame.dirty = False

    def clear(self) -> None:
        """Write back dirty pages and empty the pool. Used to force a cold
        buffer pool before measuring page-access counts."""
        self.flush_all()
        self._frames.clear()

    def reset_stats(self) -> None:
        self.logical_requests = 0
        self.physical_reads = 0
        self.hits = 0

    def close(self) -> None:
        self.flush_all()
        for f in self._files.values():
            f.close()
