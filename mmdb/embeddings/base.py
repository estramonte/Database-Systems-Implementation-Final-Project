"""The one interface every embedder (image, audio) implements, so the rest
of the system (ingestion, query embedding) never branches on media type."""

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed(self, path: str) -> np.ndarray:
        """Return a 1D float32, L2-normalized embedding of length self.dim."""


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)
