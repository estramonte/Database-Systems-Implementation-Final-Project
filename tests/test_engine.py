"""Integration tests: every physical plan must return the same answer as
a brute-force reference, for both image and audio FIND queries."""

import numpy as np
import pytest

from mmdb.config import AUDIO_EMBEDDING_DIM, IMAGE_EMBEDDING_DIM, MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE
from mmdb.engine import Engine
from mmdb.query.errors import QueryError
from mmdb.query.ast import Predicate
from mmdb.query.planner import estimate_selectivity
from mmdb.query.runner import explain_query, run_query


def _normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _make_engine(tmp_path) -> Engine:
    return Engine(
        catalog_dir=str(tmp_path / "catalog"),
        index_dir=str(tmp_path / "indexes"),
        buffer_pool_capacity=500,
    )


TAXON_GROUPS = ["Insecta", "Aves", "Plantae", "Amphibia", "Protozoa"]
TAXON_WEIGHTS = [0.10, 0.50, 0.39, 0.01, 0.001]
SPECIES = ["Rock Pigeon", "Garden Snail", "Coast Live Oak", "Western Fence Lizard"]


def _seed_images(engine: Engine, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    weights = np.array(TAXON_WEIGHTS) / sum(TAXON_WEIGHTS)
    object_ids = []
    for i in range(n):
        vec = _normalize(rng.normal(size=IMAGE_EMBEDDING_DIM)).astype(np.float32)
        taxon_group = rng.choice(TAXON_GROUPS, p=weights)
        species = rng.choice(SPECIES)
        timestamp = 1_700_000_000 + i * 1000
        lat = round(float(rng.uniform(32.5, 34.5)), 5)
        lng = round(float(rng.uniform(-120.5, -117.0)), 5)
        oid = engine.catalog.ingest_precomputed(
            MEDIA_TYPE_IMAGE, f"image/inat_{i}.jpg", 100, vec,
            {"taxon_group": str(taxon_group), "species": str(species), "lat": lat, "lng": lng,
             "width": 240, "height": 180}, timestamp,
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


def _brute_force_filtered(engine, taxon_group=None, species=None, media_type=MEDIA_TYPE_IMAGE):
    out = []
    for rec in engine.catalog.scan_live():
        if rec.media_type != media_type:
            continue
        if taxon_group is not None and rec.metadata.get("taxon_group") != taxon_group:
            continue
        if species is not None and rec.metadata.get("species") != species:
            continue
        out.append(rec)
    return sorted(out, key=lambda r: r.object_id)


def test_scan_matches_brute_force(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("scan")
    result = run_query("FIND IMAGE WHERE species = 'Rock Pigeon' LIMIT 1000", engine)
    expected = [r.object_id for r in _brute_force_filtered(engine, species="Rock Pigeon")]
    assert sorted(row["object_id"] for row in result.rows) == sorted(expected)
    assert result.plan_name == "scan"


def test_index_matches_brute_force(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("index")
    result = run_query("FIND IMAGE WHERE taxon_group = 'Insecta' LIMIT 1000", engine)
    expected = [r.object_id for r in _brute_force_filtered(engine, taxon_group="Insecta")]
    assert sorted(row["object_id"] for row in result.rows) == sorted(expected)
    assert result.plan_name == "index"


def test_index_narrows_timestamp_range_and_agrees_with_scan(engine_with_images):
    engine = engine_with_images
    mid_ts = 1_700_000_000 + 150 * 1000
    query_text = f"FIND IMAGE WHERE taxon_group = 'Aves' AND timestamp >= {mid_ts - 1000} AND timestamp < {mid_ts + 1000} LIMIT 1000"

    engine.set_strategy("index")
    idx_result = run_query(query_text, engine)
    engine.set_strategy("scan")
    scan_result = run_query(query_text, engine)

    assert sorted(r["object_id"] for r in idx_result.rows) == sorted(r["object_id"] for r in scan_result.rows)
    assert len(idx_result.rows) > 0  # make sure the window actually selects something
    for r in idx_result.rows:
        assert r["taxon_group"] == "Aves"
        assert mid_ts - 1000 <= r["timestamp"] < mid_ts + 1000


def test_index_and_scan_agree_with_extra_predicate(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("index")
    idx_result = run_query("FIND IMAGE WHERE taxon_group = 'Aves' AND species = 'Garden Snail' LIMIT 1000", engine)
    engine.set_strategy("scan")
    scan_result = run_query("FIND IMAGE WHERE taxon_group = 'Aves' AND species = 'Garden Snail' LIMIT 1000", engine)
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
    taxon_group = "Aves"
    engine.set_strategy("exact")
    # Reference: exact similarity restricted to the filtered set, computed by hand.
    candidates = _brute_force_filtered(engine, taxon_group=taxon_group)
    matrix = engine.catalog.vector_matrix(MEDIA_TYPE_IMAGE)
    rows = np.array([r.vector_slot for r in candidates])
    query_vec = matrix[rows[0]]
    scores = matrix[rows] @ query_vec
    expected_order = rows[np.argsort(-scores)[:5]]
    expected_oids = [engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, r) for r in expected_order]
    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, rows[0])

    engine.set_strategy("filter_first")
    result = run_query(f"FIND IMAGE WHERE taxon_group = '{taxon_group}' SIMILAR TO #{oid} LIMIT 5", engine)
    assert [r["object_id"] for r in result.rows] == expected_oids
    assert all(r["taxon_group"] == taxon_group for r in result.rows)


def test_vector_first_results_are_all_within_filter(engine_with_images):
    engine = engine_with_images
    taxon_group = "Plantae"
    live_rows = engine.catalog.live_vector_rows(MEDIA_TYPE_IMAGE)
    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, live_rows[0])
    engine.set_strategy("vector_first")
    result = run_query(f"FIND IMAGE WHERE taxon_group = '{taxon_group}' SIMILAR TO #{oid} LIMIT 5", engine)
    assert all(r["taxon_group"] == taxon_group for r in result.rows)


def test_auto_strategy_picks_filter_first_for_rare_taxon_group(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("auto")
    plan = explain_query("FIND IMAGE WHERE taxon_group = 'Protozoa' SIMILAR TO 'x.jpg' LIMIT 5", engine)
    assert plan.name == "filter_first"


def test_auto_strategy_picks_vector_first_for_common_taxon_group(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("auto")
    plan = explain_query("FIND IMAGE WHERE taxon_group = 'Aves' SIMILAR TO 'x.jpg' LIMIT 5", engine)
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
            r = run_query("FIND IMAGE WHERE width = 240 LIMIT 1000", engine)
        assert oid not in {row["object_id"] for row in r.rows}


def test_find_video_raises_not_supported(engine_with_images):
    engine = engine_with_images
    with pytest.raises(QueryError, match="not supported"):
        run_query("FIND VIDEO WHERE duration < 60 SIMILAR TO 'x.mp4' LIMIT 10", engine)


def test_forced_strategy_mismatch_raises_helpful_error(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("ann")
    with pytest.raises(QueryError):
        run_query("FIND IMAGE WHERE taxon_group = 'Insecta' LIMIT 10", engine)  # no SIMILAR TO

    engine.set_strategy("index")
    with pytest.raises(QueryError):
        run_query("FIND IMAGE WHERE species = 'Rock Pigeon' LIMIT 10", engine)  # not covered by any index


# -- lat/lng range predicates (negative numbers) --------------------------------

def _brute_force_box(engine, lat_lo, lat_hi, lng_lo, lng_hi, taxon_group=None):
    return sorted(
        r.object_id for r in _brute_force_filtered(engine, taxon_group=taxon_group)
        if lat_lo <= r.metadata["lat"] < lat_hi and lng_lo < r.metadata["lng"] <= lng_hi
    )


def test_lat_lng_range_predicates_with_negative_numbers_match_brute_force(engine_with_images):
    engine = engine_with_images
    engine.set_strategy("auto")
    q = "FIND IMAGE WHERE lat >= 33.0 AND lat < 34.0 AND lng > -119.5 AND lng <= -118.0 LIMIT 1000"
    result = run_query(q, engine)
    expected = _brute_force_box(engine, 33.0, 34.0, -119.5, -118.0)
    assert result.plan_name == "scan"
    assert len(expected) > 0
    assert sorted(r["object_id"] for r in result.rows) == expected


def test_index_with_lat_lng_predicates_agrees_with_scan(engine_with_images):
    engine = engine_with_images
    q = ("FIND IMAGE WHERE taxon_group = 'Aves' AND lng < -118.5 AND lat >= 33.25 "
         "AND timestamp >= 1700100000 LIMIT 1000")
    engine.set_strategy("index")
    idx = run_query(q, engine)
    engine.set_strategy("scan")
    scan = run_query(q, engine)
    assert len(idx.rows) > 0
    assert sorted(r["object_id"] for r in idx.rows) == sorted(r["object_id"] for r in scan.rows)
    assert all(r["lng"] < -118.5 and r["lat"] >= 33.25 for r in idx.rows)


def test_hybrid_with_lat_lng_predicates_both_strategies(engine_with_images):
    engine = engine_with_images
    lat_lo, lat_hi, lng_lo, lng_hi = 32.5, 34.0, -120.0, -118.0
    candidates = [r for r in _brute_force_filtered(engine, taxon_group="Aves")
                  if lat_lo <= r.metadata["lat"] < lat_hi and lng_lo < r.metadata["lng"] <= lng_hi]
    matrix = engine.catalog.vector_matrix(MEDIA_TYPE_IMAGE)
    rows = np.array([r.vector_slot for r in candidates])
    scores = matrix[rows] @ matrix[rows[0]]
    expected = [engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, r)
                for r in rows[np.argsort(-scores)[:5]]]
    oid = engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, rows[0])
    q = (f"FIND IMAGE WHERE taxon_group = 'Aves' AND lat >= {lat_lo} AND lat < {lat_hi} "
         f"AND lng > {lng_lo} AND lng <= {lng_hi} SIMILAR TO #{oid} LIMIT 5")

    engine.set_strategy("filter_first")
    ff = run_query(q, engine)
    assert [r["object_id"] for r in ff.rows] == expected

    engine.set_strategy("vector_first")
    vf = run_query(q, engine)
    assert len(vf.rows) > 0
    for r in vf.rows:
        assert r["taxon_group"] == "Aves"
        assert lat_lo <= r["lat"] < lat_hi and lng_lo < r["lng"] <= lng_hi


# -- taxon_group is shared by images and audio ---------------------------------

@pytest.fixture
def engine_mixed_media(tmp_path):
    """200 images, only 4 of them Aves (2% selectivity), plus 200 audio
    clips that are all Aves -- the shape of the real data, where birds
    dominate the audio side."""
    engine = _make_engine(tmp_path)
    rng = np.random.default_rng(7)
    for i in range(200):
        group = "Aves" if i < 4 else "Plantae"
        engine.catalog.ingest_precomputed(
            MEDIA_TYPE_IMAGE, f"image/inat_{i}.jpg", 100,
            _normalize(rng.normal(size=IMAGE_EMBEDDING_DIM)).astype(np.float32),
            {"taxon_group": group, "species": "x", "lat": 33.5, "lng": -117.8, "width": 240, "height": 180},
            1_700_000_000 + i,
        )
    for i in range(200):
        engine.catalog.ingest_precomputed(
            MEDIA_TYPE_AUDIO, f"audio/XC{i}.mp3", 100,
            _normalize(rng.normal(size=AUDIO_EMBEDDING_DIM)).astype(np.float32),
            {"taxon_group": "Aves", "species": "Song Sparrow", "lat": 33.6, "lng": -117.9,
             "quality": "A", "call_type": "song", "duration": 12.5},
            1_700_000_000 + i,
        )
    engine.build_ann_indexes()
    yield engine
    engine.close()


def test_selectivity_counts_only_the_queried_media_type(engine_mixed_media):
    """Regression: the estimate used to count matching objects of *every*
    media type over the queried type's total -- here (4 + 200) / 200 = 1.02
    for images, which wrongly chose vector-first for a 2%-selective filter."""
    engine = engine_mixed_media
    preds = [Predicate(field="taxon_group", op="=", value="Aves")]
    assert estimate_selectivity(preds, engine, "image") == pytest.approx(4 / 200)
    assert estimate_selectivity(preds, engine, "audio") == pytest.approx(1.0)
    engine.set_strategy("auto")
    plan = explain_query("FIND IMAGE WHERE taxon_group = 'Aves' SIMILAR TO 'x.jpg' LIMIT 5", engine)
    assert plan.name == "filter_first"
    plan = explain_query("FIND AUDIO WHERE taxon_group = 'Aves' SIMILAR TO 'x.wav' LIMIT 5", engine)
    assert plan.name == "vector_first"


def test_selectivity_tracks_deletes_per_media_type(engine_mixed_media):
    engine = engine_mixed_media
    preds = [Predicate(field="taxon_group", op="=", value="Aves")]
    image_aves = [r.object_id for r in _brute_force_filtered(engine, taxon_group="Aves")]
    run_query(f"DELETE {image_aves[0]}", engine)
    assert estimate_selectivity(preds, engine, "image") == pytest.approx(3 / 199)
    assert estimate_selectivity(preds, engine, "audio") == pytest.approx(1.0)


def test_shared_index_answers_each_media_type_separately(engine_mixed_media):
    engine = engine_mixed_media
    for media, code, expected_n in (("IMAGE", MEDIA_TYPE_IMAGE, 4), ("AUDIO", MEDIA_TYPE_AUDIO, 200)):
        engine.set_strategy("index")
        idx = run_query(f"FIND {media} WHERE taxon_group = 'Aves' LIMIT 1000", engine)
        engine.set_strategy("scan")
        scan = run_query(f"FIND {media} WHERE taxon_group = 'Aves' LIMIT 1000", engine)
        expected = [r.object_id for r in _brute_force_filtered(engine, taxon_group="Aves", media_type=code)]
        assert len(expected) == expected_n
        assert sorted(r["object_id"] for r in idx.rows) == sorted(expected)
        assert sorted(r["object_id"] for r in scan.rows) == sorted(expected)
        assert all(r["media_type"] == media.lower() for r in idx.rows)


def test_image_index_lookup_never_reads_audio_entries(engine_mixed_media):
    """The composite key leads with media_type, so FIND IMAGE ... taxon_group
    range-scans only image entries: 4 examined, not 4 + 200 audio Aves."""
    engine = engine_mixed_media
    tree = engine.taxon_group_ts_index.tree
    seen_keys = []
    original = tree.range_scan

    def recording_range_scan(*args, **kwargs):
        for key, value in original(*args, **kwargs):
            seen_keys.append(key)
            yield key, value

    tree.range_scan = recording_range_scan
    try:
        engine.set_strategy("index")
        result = run_query("FIND IMAGE WHERE taxon_group = 'Aves' LIMIT 1000", engine)
    finally:
        tree.range_scan = original
    assert len(result.rows) == 4
    assert result.candidates_examined == 4
    assert len(seen_keys) == 4
    assert all(k[0] == MEDIA_TYPE_IMAGE for k in seen_keys)
