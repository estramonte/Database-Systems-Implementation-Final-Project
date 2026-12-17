"""Runs one physical plan and returns (rows, candidates_examined).

For the vector-involving plans, "candidates examined" means the number of
similarity comparisons performed -- vectors compared for exact/filter-
first, the ANN candidate list size (`ef_search`, an hnswlib-reported
approximation since the library doesn't expose exact node-visit counts)
for ann/vector-first.
"""

import numpy as np

from mmdb.catalog import record_to_dict
from mmdb.config import MEDIA_TYPE_CODES
from mmdb.query.ast import FindQuery
from mmdb.query.planner import INDEXED_FIELD, predicates_support_index
from mmdb.query.predicates import coerce_value, matches
from mmdb.storage.catalog_record import CatalogRecord
from mmdb.vectorsearch.exact import exact_topk


def _media_code(query: FindQuery) -> int:
    return MEDIA_TYPE_CODES[query.media_type]


def _extract_timestamp_bounds(predicates):
    """The tightest [low, high] implied by AND-combined timestamp
    predicates. Used only to narrow the composite index's range scan; the
    full predicate list is still re-checked after the fetch, so an
    imprecise bound here could only cost extra work, never correctness."""
    low, low_incl = None, True
    high, high_incl = None, True
    for p in predicates:
        if p.field != "timestamp":
            continue
        v = coerce_value(p.field, p.value)
        if p.op in (">", ">="):
            incl = p.op == ">="
            if low is None or v > low or (v == low and not incl):
                low, low_incl = v, incl
        elif p.op in ("<", "<="):
            incl = p.op == "<="
            if high is None or v < high or (v == high and not incl):
                high, high_incl = v, incl
    return low, high, low_incl, high_incl


def _metadata_candidates(query: FindQuery, engine, use_index: bool):
    """Live CatalogRecords of the right media type matching every WHERE
    predicate. Returns (records, examined) where `examined` is rows
    scanned (full scan) or RIDs fetched (index)."""
    media_code = _media_code(query)
    records = []

    if use_index:
        taxon_group = next(p.value for p in query.predicates if p.field == INDEXED_FIELD and p.op == "=")
        ts_low, ts_high, low_incl, high_incl = _extract_timestamp_bounds(query.predicates)
        rids = engine.taxon_group_ts_index.rids_for_taxon_group(
            media_code, taxon_group, ts_low, ts_high, low_incl, high_incl,
        )
        examined = len(rids)
        for rid in rids:
            raw = engine.catalog.heap.get(rid)
            if raw is None:
                continue
            rec = CatalogRecord.deserialize(raw)
            if rec.deleted or rec.media_type != media_code:
                continue
            if matches(query.predicates, record_to_dict(rec)):
                records.append(rec)
        return records, examined

    examined = 0
    for rec in engine.catalog.scan_live():
        if rec.media_type != media_code:
            continue
        examined += 1
        if matches(query.predicates, record_to_dict(rec)):
            records.append(rec)
    return records, examined


def _rows_from_records(records, limit) -> list[dict]:
    records = sorted(records, key=lambda r: r.object_id)
    return [record_to_dict(r) for r in records[:limit]]


def run_scan(query: FindQuery, engine) -> tuple[list[dict], int]:
    records, examined = _metadata_candidates(query, engine, use_index=False)
    return _rows_from_records(records, query.limit), examined


def run_index(query: FindQuery, engine) -> tuple[list[dict], int]:
    records, examined = _metadata_candidates(query, engine, use_index=True)
    return _rows_from_records(records, query.limit), examined


def _rows_from_vector_hits(hits: list[tuple[int, float]], engine) -> list[dict]:
    rows = []
    for oid, score in hits:
        row = engine.catalog.get(oid)
        if row is None:
            continue
        row["similarity"] = score
        rows.append(row)
    return rows


def run_exact(query: FindQuery, engine, query_vector: np.ndarray) -> tuple[list[dict], int]:
    media_code = _media_code(query)
    matrix = engine.catalog.vector_matrix(media_code)
    live_rows = engine.catalog.live_vector_rows(media_code)
    examined = len(live_rows)
    top = exact_topk(query_vector, matrix, k=query.limit, candidate_rows=live_rows)
    hits = [(engine.catalog.object_id_for_vector_row(media_code, row), score) for row, score in top]
    return _rows_from_vector_hits(hits, engine), examined


def run_ann(query: FindQuery, engine, query_vector: np.ndarray) -> tuple[list[dict], int]:
    media_code = _media_code(query)
    ann = engine.ann_indexes.get((media_code, engine.active_ann_config))
    if ann is None:
        raise RuntimeError(
            f"no ANN index built for {query.media_type}/{engine.active_ann_config}; "
            "run scripts/ingest.py to build it"
        )
    hits = ann.knn_query(query_vector, k=query.limit)
    examined = ann.config.ef_search
    return _rows_from_vector_hits(hits, engine), examined


def run_filter_first(query: FindQuery, engine, query_vector: np.ndarray) -> tuple[list[dict], int]:
    media_code = _media_code(query)
    use_index = predicates_support_index(query.predicates)
    records, _ = _metadata_candidates(query, engine, use_index=use_index)
    candidate_rows = np.array([r.vector_slot for r in records if r.vector_slot != -1], dtype=int)
    matrix = engine.catalog.vector_matrix(media_code)
    top = exact_topk(query_vector, matrix, k=query.limit, candidate_rows=candidate_rows)
    hits = [(engine.catalog.object_id_for_vector_row(media_code, row), score) for row, score in top]
    return _rows_from_vector_hits(hits, engine), len(candidate_rows)


def run_vector_first(query: FindQuery, engine, query_vector: np.ndarray) -> tuple[list[dict], int]:
    media_code = _media_code(query)
    ann = engine.ann_indexes.get((media_code, engine.active_ann_config))
    if ann is None:
        raise RuntimeError(
            f"no ANN index built for {query.media_type}/{engine.active_ann_config}; "
            "run scripts/ingest.py to build it"
        )
    k = query.limit
    total_live = len(engine.catalog.live_vector_rows(media_code))
    overfetch = k * 2  # "k x overfetch": start above 1x, then double until satisfied
    examined = 0
    survivors: list[dict] = []
    while True:
        hits = ann.knn_query(query_vector, k=max(1, min(overfetch, total_live)))
        examined = len(hits)
        survivors = []
        for oid, score in hits:
            row = engine.catalog.get(oid)
            if row is None:
                continue
            if matches(query.predicates, row):
                row["similarity"] = score
                survivors.append(row)
        if len(survivors) >= k or overfetch >= total_live:
            break
        overfetch *= 2
    return survivors[:k], examined


PLAN_RUNNERS_NO_VECTOR = {"scan": run_scan, "index": run_index}
PLAN_RUNNERS_WITH_VECTOR = {
    "exact": run_exact, "ann": run_ann, "filter_first": run_filter_first, "vector_first": run_vector_first,
}
