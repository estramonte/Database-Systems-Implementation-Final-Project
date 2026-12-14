import numpy as np

from mmdb.vectorsearch.ann import ANNIndex, CONFIG_A
from mmdb.vectorsearch.exact import exact_topk


def _normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _random_matrix(n, dim, seed):
    rng = np.random.default_rng(seed)
    return _normalize(rng.normal(size=(n, dim)).astype(np.float32))


def test_exact_topk_matches_brute_force():
    matrix = _random_matrix(200, 32, seed=1)
    query = matrix[7].copy()
    top = exact_topk(query, matrix, k=5)
    assert top[0][0] == 7
    assert abs(top[0][1] - 1.0) < 1e-5
    scores_all = matrix @ query
    expected_order = list(np.argsort(-scores_all)[:5])
    assert [i for i, _ in top] == expected_order


def test_exact_topk_respects_candidate_rows():
    matrix = _random_matrix(100, 16, seed=2)
    query = matrix[3].copy()
    candidates = np.array([1, 3, 5, 10, 50])
    top = exact_topk(query, matrix, k=3, candidate_rows=candidates)
    assert all(row in candidates for row, _ in top)
    assert top[0][0] == 3


def test_exact_topk_empty_candidates_returns_empty():
    matrix = _random_matrix(10, 8, seed=3)
    assert exact_topk(matrix[0], matrix, k=5, candidate_rows=np.array([], dtype=int)) == []


def test_ann_index_recall_on_separated_clusters(tmp_path):
    rng = np.random.default_rng(4)
    dim = 32
    n = 500
    matrix = _normalize(rng.normal(size=(n, dim)).astype(np.float32))
    object_ids = np.arange(1000, 1000 + n)

    index = ANNIndex(dim=dim, config=CONFIG_A, max_elements=n + 10)
    index.add_items(matrix, object_ids)

    hits = 0
    for i in range(20):
        query = matrix[i]
        exact = {row for row, _ in exact_topk(query, matrix, k=10)}
        ann = {oid - 1000 for oid, _ in index.knn_query(query, k=10)}
        hits += len(exact & ann)
    recall = hits / (20 * 10)
    assert recall > 0.9  # small, well-formed index should recall almost everything


def test_ann_save_and_load_round_trip(tmp_path):
    matrix = _random_matrix(100, 16, seed=5)
    object_ids = np.arange(100)
    index = ANNIndex(dim=16, config=CONFIG_A, max_elements=200)
    index.add_items(matrix, object_ids)
    path = str(tmp_path / "idx.hnsw")
    index.save(path)

    reloaded = ANNIndex.load(path, dim=16, config=CONFIG_A, max_elements=200)
    query = matrix[0]
    original_result = index.knn_query(query, k=5)
    reloaded_result = reloaded.knn_query(query, k=5)
    assert original_result == reloaded_result


def test_ann_mark_deleted_excludes_from_results():
    matrix = _random_matrix(50, 16, seed=6)
    object_ids = np.arange(50)
    index = ANNIndex(dim=16, config=CONFIG_A, max_elements=100)
    index.add_items(matrix, object_ids)

    query = matrix[0]
    top_before = [oid for oid, _ in index.knn_query(query, k=1)]
    assert top_before == [0]

    index.mark_deleted(0)
    top_after = [oid for oid, _ in index.knn_query(query, k=1)]
    assert 0 not in top_after
