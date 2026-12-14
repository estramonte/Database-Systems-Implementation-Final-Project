"""hnswlib wrapper. Labels are our own object_ids (not vector row indices),
so `mark_deleted` and incremental `add_items` line up directly with the
catalog's delete and scale-up ingestion without a second translation
table.
"""

from dataclasses import dataclass

import hnswlib
import numpy as np


@dataclass
class ANNConfig:
    name: str
    M: int
    ef_construction: int
    ef_search: int


CONFIG_A = ANNConfig(name="A", M=16, ef_construction=100, ef_search=32)
CONFIG_B = ANNConfig(name="B", M=32, ef_construction=200, ef_search=128)
CONFIGS = {"A": CONFIG_A, "B": CONFIG_B}


class ANNIndex:
    """hnswlib space='cosine'; vectors are pre-normalized so this is
    equivalent to exact cosine distance for consistency with exact_topk."""

    def __init__(self, dim: int, config: ANNConfig, max_elements: int):
        self.dim = dim
        self.config = config
        self.max_elements = max_elements
        self.index = hnswlib.Index(space="cosine", dim=dim)
        self.index.init_index(max_elements=max_elements, M=config.M, ef_construction=config.ef_construction)
        self.index.set_ef(config.ef_search)
        self._deleted: set[int] = set()

    def add_items(self, vectors: np.ndarray, object_ids: np.ndarray) -> None:
        self.index.add_items(vectors, object_ids)

    def mark_deleted(self, object_id: int) -> None:
        self.index.mark_deleted(object_id)
        self._deleted.add(object_id)

    def set_ef_search(self, ef_search: int) -> None:
        self.config.ef_search = ef_search
        self.index.set_ef(ef_search)

    def knn_query(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Top-k (object_id, cosine_similarity), descending by score."""
        n = self.index.get_current_count() - len(self._deleted)
        if n <= 0:
            return []
        k = min(k, n)
        labels, distances = self.index.knn_query(query, k=k)
        return [(int(label), 1.0 - float(dist)) for label, dist in zip(labels[0], distances[0])]

    def save(self, path: str) -> None:
        self.index.save_index(path)

    @staticmethod
    def load(path: str, dim: int, config: ANNConfig, max_elements: int) -> "ANNIndex":
        obj = ANNIndex.__new__(ANNIndex)
        obj.dim = dim
        obj.config = config
        obj.max_elements = max_elements
        obj.index = hnswlib.Index(space="cosine", dim=dim)
        obj.index.load_index(path, max_elements=max_elements)
        obj.index.set_ef(config.ef_search)
        obj._deleted = set()
        return obj
