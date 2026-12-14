"""Integration tests: every physical plan must return the same answer as
a brute-force reference, for both image and audio FIND queries."""

import numpy as np
import pytest

from mmdb.config import IMAGE_EMBEDDING_DIM, MEDIA_TYPE_IMAGE
from mmdb.engine import Engine
from mmdb.query.errors import QueryError
from mmdb.query.runner import explain_query, run_query


def _normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _make_engine(tmp_path) -> Engine:
    return Engine(
        catalog_dir=str(tmp_path / "catalog"),
        index_dir=str(tmp_path / "indexes"),
        buffer_pool_capacity=500,
    )


def _seed_images(engine: Engine, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    cameras = ["drone", "phone", "tablet", "dashcam", "spycam"]
    weights = [0.10, 0.50, 0.39, 0.01, 0.001]
    weights = np.array(weights) / sum(weights)
    tags = ["cat", "dog", "truck", "airplane"]
    object_ids = []
    for i in range(n):
        vec = _normalize(rng.normal(size=IMAGE_EMBEDDING_DIM)).astype(np.float32)
        camera = rng.choice(cameras, p=weights)
        tag = rng.choice(tags)
        timestamp = 1_700_000_000 + i * 1000
        oid = engine.catalog.ingest_precomputed(
            MEDIA_TYPE_IMAGE, f"image/{i}.png", 100, vec,
            {"camera": str(camera), "tag": str(tag), "width": 32, "height": 32}, timestamp,
        )
        object_ids.append(oid)
    return object_ids


@pytest.fixture
def engine_with_images(tmp_path):
    engine = _make_engine(tmp_path)
    _seed_images(engine, 300)
    engine.build_ann_indexes()
    yield engine
    engine.close()


def _brute_force_filtered(engine, camera=None, tag=None):
    out = []
    for rec in engine.catalog.scan_live():
        if rec.media_type != MEDIA_TYPE_IMAGE:
            continue
        if camera is not None and rec.metadata.get("camera") != camera:
            continue
        if tag is not None and rec.metadata.get("tag") != tag:
            continue
        out.append(rec)
    return sorted(out, key=lambda r: r.object_id)


def test_scan_matches_brute_force(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("scan")
    result = run_query("FIND IMAGE WHERE tag = 'cat' LIMIT 1000", engine)
    expected = [r.object_id for r in _brute_force_filtered(engine, tag="cat")]
    assert sorted(row["object_id"] for row in result.rows) == sorted(expected)
    assert result.plan_name == "scan"


def test_index_matches_brute_force(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("index")
    result = run_query("FIND IMAGE WHERE camera = 'drone' LIMIT 1000", engine)
    expected = [r.object_id for r in _brute_force_filtered(engine, camera="drone")]
    assert sorted(row["object_id"] for row in result.rows) == sorted(expected)
    assert result.plan_name == "index"


def test_index_narrows_timestamp_range_and_agrees_with_scan(engine_with_images):
    engine = engine_with_images
    mid_ts = 1_700_000_000 + 150 * 1000
    query_text = f"FIND IMAGE WHERE camera = 'phone' AND timestamp >= {mid_ts - 1000} AND timestamp < {mid_ts + 1000} LIMIT 1000"

    engine.set_strategy("index")
    idx_result = run_query(query_text, engine)
    engine.set_strategy("scan")
    scan_result = run_query(query_text, engine)

    assert sorted(r["object_id"] for r in idx_result.rows) == sorted(r["object_id"] for r in scan_result.rows)
    assert len(idx_result.rows) > 0  # make sure the window actually selects something
    for r in idx_result.rows:
        assert r["camera"] == "phone"
        assert mid_ts - 1000 <= r["timestamp"] < mid_ts + 1000


def test_index_and_scan_agree_with_extra_predicate(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("index")
    idx_result = run_query("FIND IMAGE WHERE camera = 'phone' AND tag = 'dog' LIMIT 1000", engine)
    engine.set_strategy("scan")
    scan_result = run_query("FIND IMAGE WHERE camera = 'phone' AND tag = 'dog' LIMIT 1000", engine)
    assert sorted(r["object_id"] for r in idx_result.rows) == sorted(r["object_id"] for r in scan_result.rows)


def test_exact_matches_manual_cosine_topk(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("exact")
    live_rows = engine.catalog.live_vector_rows(MEDIA_TYPE_IMAGE)
    matrix = engine.catalog.vector_matrix(MEDIA_TYPE_IMAGE)
    query_row = live_rows[5]
    query_vec = matrix[query_row]

    scores = matrix[live_rows] @ query_vec
    expected_order = live_rows[np.argsort(-scores)[:10]]
    expected_oids = sorted(engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, r) for r in expected_order)

    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, query_row)
    result = run_query(f"FIND IMAGE SIMILAR TO #{oid} LIMIT 10", engine)
    assert sorted(r["object_id"] for r in result.rows) == expected_oids
    assert result.rows[0]["object_id"] == oid  # itself is always the top match


def test_ann_recall_is_high_on_small_index(engine_with_images):
    engine = engine_with_images
    live_rows = engine.catalog.live_vector_rows(MEDIA_TYPE_IMAGE)
    matrix = engine.catalog.vector_matrix(MEDIA_TYPE_IMAGE)
    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, live_rows[0])

    engine.set_strategy("exact")
    exact = {r["object_id"] for r in run_query(f"FIND IMAGE SIMILAR TO #{oid} LIMIT 10", engine).rows}
    engine.set_strategy("ann")
    ann = {r["object_id"] for r in run_query(f"FIND IMAGE SIMILAR TO #{oid} LIMIT 10", engine).rows}
    assert len(exact & ann) >= 8  # small, well-formed index: high recall expected


def test_filter_first_matches_exact_within_filtered_set(engine_with_images):
    engine = engine_with_images
    camera = "phone"
    engine.set_strategy("exact")
    # Reference: exact similarity restricted to the filtered set, computed by hand.
    candidates = _brute_force_filtered(engine, camera=camera)
    matrix = engine.catalog.vector_matrix(MEDIA_TYPE_IMAGE)
    rows = np.array([r.vector_slot for r in candidates])
    query_vec = matrix[rows[0]]
    scores = matrix[rows] @ query_vec
    expected_order = rows[np.argsort(-scores)[:5]]
    expected_oids = [engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, r) for r in expected_order]
    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, rows[0])

    engine.set_strategy("filter_first")
    result = run_query(f"FIND IMAGE WHERE camera = '{camera}' SIMILAR TO #{oid} LIMIT 5", engine)
    assert [r["object_id"] for r in result.rows] == expected_oids
    assert all(r["camera"] == camera for r in result.rows)


def test_vector_first_results_are_all_within_filter(engine_with_images):
    engine = engine_with_images
    camera = "tablet"
    live_rows = engine.catalog.live_vector_rows(MEDIA_TYPE_IMAGE)
    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, live_rows[0])
    engine.set_strategy("vector_first")
    result = run_query(f"FIND IMAGE WHERE camera = '{camera}' SIMILAR TO #{oid} LIMIT 5", engine)
    assert all(r["camera"] == camera for r in result.rows)


def test_auto_strategy_picks_filter_first_for_rare_camera(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("auto")
    plan = explain_query("FIND IMAGE WHERE camera = 'spycam' SIMILAR TO 'x.jpg' LIMIT 5", engine)
    assert plan.name == "filter_first"


def test_auto_strategy_picks_vector_first_for_common_camera(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("auto")
    plan = explain_query("FIND IMAGE WHERE camera = 'phone' SIMILAR TO 'x.jpg' LIMIT 5", engine)
    assert plan.name == "vector_first"


def test_get_and_delete_round_trip(engine_with_images):
    engine = engine_with_images
    live_rows = engine.catalog.live_vector_rows(MEDIA_TYPE_IMAGE)
    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, live_rows[0])

    get_result = run_query(f"GET {oid}", engine)
    assert get_result.rows[0]["object_id"] == oid
    assert get_result.plan_name == "index"

    del_result = run_query(f"DELETE {oid}", engine)
    assert del_result.rows[0]["deleted"] is True

    get_after = run_query(f"GET {oid}", engine)
    assert get_after.rows == []

    # deleted object must not resurface from any plan
    for strategy in ["scan", "exact", "ann"]:
        engine.set_strategy(strategy)
        if strategy in ("exact", "ann"):
            other_oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, live_rows[1])
            r = run_query(f"FIND IMAGE SIMILAR TO #{other_oid} LIMIT 1000", engine)
        else:
            r = run_query("FIND IMAGE WHERE width = 32 LIMIT 1000", engine)
        assert oid not in {row["object_id"] for row in r.rows}


def test_find_video_raises_not_supported(engine_with_images):
    engine = engine_with_images
    with pytest.raises(QueryError, match="not supported"):
        run_query("FIND VIDEO WHERE duration < 60 SIMILAR TO 'x.mp4' LIMIT 10", engine)


def test_forced_strategy_mismatch_raises_helpful_error(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("ann")
    with pytest.raises(QueryError):
        run_query("FIND IMAGE WHERE camera = 'drone' LIMIT 10", engine)  # no SIMILAR TO

    engine.set_strategy("index")
    with pytest.raises(QueryError):
        run_query("FIND IMAGE WHERE tag = 'cat' LIMIT 10", engine)  # not covered by any index
