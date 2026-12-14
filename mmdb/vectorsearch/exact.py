"""Ground-truth vector search: brute-force cosine similarity over every
live candidate. Vectors are already L2-normalized at ingest time, so
cosine similarity reduces to a plain dot product.
"""

import numpy as np


def exact_topk(query: np.ndarray, matrix: np.ndarray, k: int,
                candidate_rows: np.ndarray | None = None) -> list[tuple[int, float]]:
    """Top-k (row_index, cosine_similarity) pairs, descending by score.

    If `candidate_rows` is given, only those rows of `matrix` are
    considered (used by the filter-first hybrid plan); otherwise every row
    is a candidate (the Stage 3 baseline, and the vector-first hybrid
    plan's underlying exhaustive fallback).
    """
    if matrix.shape[0] == 0:
        return []
    if candidate_rows is not None:
        if len(candidate_rows) == 0:
            return []
        scores = matrix[candidate_rows] @ query
        k = min(k, len(candidate_rows))
        top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
        top = top[np.argsort(-scores[top])]
        return [(int(candidate_rows[i]), float(scores[i])) for i in top]

    scores = matrix @ query
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
    top = top[np.argsort(-scores[top])]
    return [(int(i), float(scores[i])) for i in top]
