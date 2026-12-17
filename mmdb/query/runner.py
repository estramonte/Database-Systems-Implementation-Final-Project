"""Top-level entry point used by both the CLI and the benchmark script:
parse -> plan -> (embed query target) -> execute -> package a QueryResult
with the latency/page-count instrumentation Stage 5 needs.

Query-embedding time is measured separately from search latency and
excluded from it, per the project spec.
"""

import time

from mmdb.catalog import record_to_dict
from mmdb.config import MEDIA_TYPE_CODES
from mmdb.query.ast import DeleteQuery, FindQuery, GetQuery, SimilarToFile, SimilarToObject
from mmdb.query.errors import QueryError
from mmdb.query.executor import PLAN_RUNNERS_NO_VECTOR, PLAN_RUNNERS_WITH_VECTOR
from mmdb.query.parser import parse_query
from mmdb.query.planner import PlanChoice, plan_find
from mmdb.query.result import QueryResult
from mmdb.storage.catalog_record import CatalogRecord

VECTOR_PLANS = set(PLAN_RUNNERS_WITH_VECTOR)


def embed_file(path: str, media_type: str, engine) -> tuple:
    """Embed a file for SIMILAR TO 'path'. Returns (vector, embedding_ms).
    Public so callers that issue many queries against the same file (the
    benchmark, across strategies/taxon groups) can embed once and reuse it."""
    embedder = engine.catalog.image_embedder if media_type == "image" else engine.catalog.audio_embedder
    t0 = time.perf_counter()
    try:
        vec = embedder.embed(path)
    except FileNotFoundError:
        raise QueryError(f"file not found: {path!r}")
    except Exception as exc:  # decoding errors etc. -- never a raw traceback to the user
        raise QueryError(f"could not read {path!r}: {exc}")
    return vec, (time.perf_counter() - t0) * 1000


def _embed_target(query: FindQuery, engine) -> tuple:
    """Returns (query_vector, embedding_ms)."""
    target = query.similar_to

    if isinstance(target, SimilarToFile):
        return embed_file(target.path, query.media_type, engine)

    if isinstance(target, SimilarToObject):
        row = engine.catalog.get(target.object_id)
        if row is None:
            raise QueryError(f"object {target.object_id} not found (or deleted)")
        if row["media_type"] != query.media_type:
            raise QueryError(
                f"object {target.object_id} is {row['media_type']}, not {query.media_type}"
            )
        media_code = MEDIA_TYPE_CODES[query.media_type]
        vec = engine.catalog.vector_stores[media_code].get(row["vector_slot"])
        return vec, 0.0

    raise QueryError("SIMILAR TO requires a file path or #object_id")


def _run_get(query: GetQuery, engine) -> QueryResult:
    bp = engine.catalog.bp
    before_req, before_phys = bp.logical_requests, bp.physical_reads
    t0 = time.perf_counter()

    if engine.strategy in ("auto", "index"):
        plan = PlanChoice("index", "object_id point lookup via the unique B+ tree" if engine.strategy == "auto"
                          else "forced by '.set strategy index'")
        rid = engine.object_id_index.lookup(query.object_id)
        row = None
        if rid is not None:
            raw = engine.catalog.heap.get(rid)
            if raw is not None:
                rec = CatalogRecord.deserialize(raw)
                if not rec.deleted:
                    row = record_to_dict(rec)
        candidates = 1 if rid is not None else 0
    elif engine.strategy == "scan":
        plan = PlanChoice("scan", "forced by '.set strategy scan'")
        row, candidates = None, 0
        for rec in engine.catalog.scan_live():
            candidates += 1
            if rec.object_id == query.object_id:
                row = record_to_dict(rec)
                break
    else:
        raise QueryError(f"'.set strategy {engine.strategy}' does not apply to GET")

    latency_ms = (time.perf_counter() - t0) * 1000
    return QueryResult(
        plan_name=plan.name, plan_reason=plan.reason,
        rows=[row] if row is not None else [],
        latency_ms=latency_ms, embedding_ms=0.0, candidates_examined=candidates,
        page_requests=bp.logical_requests - before_req, physical_reads=bp.physical_reads - before_phys,
    )


def _run_delete(query: DeleteQuery, engine) -> QueryResult:
    bp = engine.catalog.bp
    before_req, before_phys = bp.logical_requests, bp.physical_reads
    t0 = time.perf_counter()

    row = engine.catalog.get(query.object_id)
    deleted = False
    if row is not None:
        deleted = engine.catalog.delete(query.object_id)
        if deleted:
            media_code = MEDIA_TYPE_CODES[row["media_type"]]
            for (mt, _config_name), ann in engine.ann_indexes.items():
                if mt == media_code:
                    ann.mark_deleted(query.object_id)

    latency_ms = (time.perf_counter() - t0) * 1000
    return QueryResult(
        plan_name="delete", plan_reason="index lookup, then tombstone in heap/B+trees/ANN",
        rows=[{"object_id": query.object_id, "deleted": deleted}],
        latency_ms=latency_ms, embedding_ms=0.0, candidates_examined=1 if row is not None else 0,
        page_requests=bp.logical_requests - before_req, physical_reads=bp.physical_reads - before_phys,
    )


def run_planned_find(query: FindQuery, engine, plan: PlanChoice, query_vector=None,
                      embedding_ms: float = 0.0) -> QueryResult:
    """Execute an already-planned FIND, given a precomputed query vector
    when the plan needs one. Split out from `_run_find` so a caller doing
    many queries against the *same* SIMILAR TO target (as the benchmark
    does, across strategies/taxon groups) can embed it once and reuse the
    vector, instead of paying CPU CLIP/MFCC inference again per call.
    """
    bp = engine.catalog.bp
    before_req, before_phys = bp.logical_requests, bp.physical_reads
    t0 = time.perf_counter()

    if plan.name in PLAN_RUNNERS_NO_VECTOR:
        rows, candidates = PLAN_RUNNERS_NO_VECTOR[plan.name](query, engine)
    else:
        rows, candidates = PLAN_RUNNERS_WITH_VECTOR[plan.name](query, engine, query_vector)

    latency_ms = (time.perf_counter() - t0) * 1000
    return QueryResult(
        plan_name=plan.name, plan_reason=plan.reason, rows=rows,
        latency_ms=latency_ms, embedding_ms=embedding_ms, candidates_examined=candidates,
        page_requests=bp.logical_requests - before_req, physical_reads=bp.physical_reads - before_phys,
    )


def _run_find(query: FindQuery, engine) -> QueryResult:
    plan = plan_find(query, engine)  # may raise QueryError (video, bad strategy override)
    query_vector, embedding_ms = (None, 0.0)
    if plan.name in VECTOR_PLANS:
        query_vector, embedding_ms = _embed_target(query, engine)
    return run_planned_find(query, engine, plan, query_vector, embedding_ms)


def run_query(text: str, engine) -> QueryResult:
    query = parse_query(text)
    if isinstance(query, GetQuery):
        return _run_get(query, engine)
    if isinstance(query, DeleteQuery):
        return _run_delete(query, engine)
    return _run_find(query, engine)


def explain_query(text: str, engine) -> PlanChoice:
    """EXPLAIN support: choose (but don't run) the plan for `text`."""
    query = parse_query(text)
    if isinstance(query, GetQuery):
        return PlanChoice("index" if engine.strategy in ("auto", "index") else engine.strategy,
                           "object_id point lookup via the unique B+ tree")
    if isinstance(query, DeleteQuery):
        return PlanChoice("delete", "index lookup, then tombstone in heap/B+trees/ANN")
    return plan_find(query, engine)
