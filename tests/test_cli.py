import io

import numpy as np

from mmdb.__main__ import run_repl
from mmdb.config import IMAGE_EMBEDDING_DIM, MEDIA_TYPE_IMAGE
from mmdb.engine import Engine


def _make_engine(tmp_path) -> Engine:
    engine = Engine(catalog_dir=str(tmp_path / "catalog"), index_dir=str(tmp_path / "indexes"),
                     buffer_pool_capacity=200)
    rng = np.random.default_rng(0)
    for i in range(20):
        vec = rng.normal(size=IMAGE_EMBEDDING_DIM).astype(np.float32)
        vec /= np.linalg.norm(vec)
        engine.catalog.ingest_precomputed(
            MEDIA_TYPE_IMAGE, f"image/{i}.png", 100, vec, {"taxon_group": "Insecta", "species": "Monarch"}, timestamp=1000 + i,
        )
    engine.build_ann_indexes()
    return engine


def _run(engine, commands: str) -> str:
    out = io.StringIO()
    import sys
    old_stdout = sys.stdout
    sys.stdout = out
    try:
        run_repl(engine, input_stream=io.StringIO(commands))
    finally:
        sys.stdout = old_stdout
    return out.getvalue()


def test_get_and_find_through_repl(tmp_path):
    engine = _make_engine(tmp_path)
    output = _run(engine, "GET 0\nFIND IMAGE WHERE taxon_group = 'Insecta' LIMIT 5\n")
    assert "plan: index" in output
    assert "#0" in output


def test_explain_does_not_execute(tmp_path):
    engine = _make_engine(tmp_path)
    output = _run(engine, "EXPLAIN FIND IMAGE WHERE taxon_group = 'Insecta' LIMIT 5\n")
    assert "plan: index" in output
    assert "candidates examined" not in output  # EXPLAIN prints only the plan


def test_set_strategy_and_bad_command(tmp_path):
    engine = _make_engine(tmp_path)
    output = _run(engine, ".set strategy scan\n.set strategy bogus\ngarbage input\n")
    assert "strategy set to 'scan'" in output
    assert "unknown strategy" in output
    assert "error:" in output  # the malformed query


def test_malformed_query_prints_error_not_traceback(tmp_path):
    engine = _make_engine(tmp_path)
    output = _run(engine, "FIND BANANA\n")
    assert "error:" in output
    assert "Traceback" not in output


def test_set_ann_config(tmp_path):
    engine = _make_engine(tmp_path)
    output = _run(engine, ".set ann B\n")
    assert "ANN config set to 'B'" in output
    assert engine.active_ann_config == "B"
