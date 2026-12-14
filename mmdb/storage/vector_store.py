"""A contiguous, memory-mapped float32 file of L2-normalized embeddings for
one media type. Row index == vector_slot stored in the catalog record.

Appends go through a plain buffered file handle; reads go through a numpy
memmap re-opened whenever the row count changes, since numpy can't grow a
memmap in place. This split (append-handle vs. read-mmap) is a storage
decision documented in DECISIONS.md.
"""

import os

import numpy as np


class VectorStore:
    def __init__(self, path: str, dim: int):
        self.path = path
        self.dim = dim
        self.row_bytes = dim * 4
        if not os.path.exists(path):
            open(path, "wb").close()
        self._append_fh = open(path, "ab")
        self._mmap: np.memmap | None = None
        self._mmap_rows = -1

    @property
    def count(self) -> int:
        return os.path.getsize(self.path) // self.row_bytes

    def append(self, vector: np.ndarray) -> int:
        assert vector.shape == (self.dim,)
        row = self.count
        self._append_fh.write(vector.astype(np.float32).tobytes())
        self._append_fh.flush()
        return row

    def _matrix(self) -> np.memmap:
        rows = self.count
        if self._mmap is None or self._mmap_rows != rows:
            self._mmap = np.memmap(self.path, dtype=np.float32, mode="r", shape=(rows, self.dim)) if rows else None
            self._mmap_rows = rows
        return self._mmap

    def get(self, row: int) -> np.ndarray:
        return np.array(self._matrix()[row])

    def all_vectors(self) -> np.ndarray:
        """A read-only view over every stored (including deleted) vector."""
        m = self._matrix()
        return m if m is not None else np.empty((0, self.dim), dtype=np.float32)

    def close(self) -> None:
        self._append_fh.close()
