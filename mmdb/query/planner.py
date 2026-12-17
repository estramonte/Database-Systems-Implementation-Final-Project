"""Chooses a physical plan for a FIND query: full scan, B+ tree index
lookup, exact vector scan, ANN, or one of the two hybrid orderings.

In "auto" mode the choice is driven by (a) which clauses the query has and
(b), for hybrid queries, an estimated selectivity compared against
`engine.hybrid_selectivity_threshold` -- the crossover point Stage 5's
benchmark measures (see DECISIONS.md). `.set strategy ...` overrides auto
mode entirely; an override incompatible with the query's shape is a
QueryError, not a silent fallback.
"""

from dataclasses import dataclass

from mmdb.query.ast import FindQuery
from mmdb.query.errors import QueryError
from mmdb.query.predicates import coerce_value


@dataclass
class PlanChoice:
    name: str
    reason: str


# The string field of the composite (media_type, taxon_group, timestamp) B+ tree key.
INDEXED_FIELD = "taxon_group"


def predicates_support_index(predicates) -> bool:
    return any(p.field == INDEXED_FIELD and p.op == "=" for p in predicates)


def estimate_selectivity(predicates, engine, media_type: str) -> float:
    """Product of per-equality-predicate match fractions, using the
    catalog's per-value live counts. Range predicates aren't represented
    by point counts, so they contribute no narrowing to this estimate --
    documented simplification.

    Numerator and denominator both count only objects of `media_type`:
    a field shared by images and audio (e.g. taxon_group) must not let the
    other media type's matches inflate the estimate."""
    total = engine.catalog.value_counts["media_type"].get(media_type, 0)
    if total == 0:
        return 1.0
    selectivity = 1.0
    for p in predicates:
        if p.op != "=":
            continue
        value = coerce_value(p.field, p.value)
        count = engine.catalog.value_counts_by_media[media_type].get(p.field, {}).get(value, 0)
        selectivity *= count / total
    return selectivity


def plan_find(query: FindQuery, engine) -> PlanChoice:
    if query.media_type == "video":
        raise QueryError("FIND VIDEO is not supported: this system indexes images and audio only")

    has_pred = bool(query.predicates)
    has_sim = query.similar_to is not None

    if engine.strategy != "auto":
        return _forced_plan(query, engine, has_pred, has_sim)

    if not has_pred and not has_sim:
        return PlanChoice("scan", "no WHERE or SIMILAR TO clause: full metadata scan")

    if has_pred and not has_sim:
        if predicates_support_index(query.predicates):
            return PlanChoice("index", "WHERE taxon_group = '...' is covered by the (media_type, taxon_group, timestamp) B+ tree")
        return PlanChoice("scan", "WHERE predicate(s) not covered by any index: full metadata scan")

    if has_sim and not has_pred:
        return PlanChoice(
            "ann",
            f"SIMILAR TO with no predicate: ANN (config {engine.active_ann_config}) is the default for speed "
            "(use '.set strategy exact' for the exhaustive baseline)",
        )

    selectivity = estimate_selectivity(query.predicates, engine, query.media_type)
    threshold = engine.hybrid_selectivity_threshold
    if selectivity <= threshold:
        return PlanChoice(
            "filter_first",
            f"estimated selectivity {selectivity:.4f} <= threshold {threshold:.4f}: "
            "filter first, then exact similarity on the (small) survivor set",
        )
    return PlanChoice(
        "vector_first",
        f"estimated selectivity {selectivity:.4f} > threshold {threshold:.4f}: "
        "ANN first, then filter with overfetch",
    )


def _forced_plan(query: FindQuery, engine, has_pred: bool, has_sim: bool) -> PlanChoice:
    s = engine.strategy
    reason = f"forced by '.set strategy {s}'"

    if s == "scan":
        if has_sim:
            raise QueryError("'.set strategy scan' has no similarity step, but this query has SIMILAR TO")
        return PlanChoice("scan", reason)

    if s == "index":
        if has_sim:
            raise QueryError("'.set strategy index' has no similarity step, but this query has SIMILAR TO")
        if not predicates_support_index(query.predicates):
            raise QueryError("'.set strategy index' requires a WHERE taxon_group = '...' predicate")
        return PlanChoice("index", reason)

    if s in ("exact", "ann"):
        if not has_sim:
            raise QueryError(f"'.set strategy {s}' requires a SIMILAR TO clause")
        if has_pred:
            raise QueryError(
                f"'.set strategy {s}' ignores WHERE predicates; "
                "use filter_first/vector_first for hybrid queries"
            )
        return PlanChoice(s, reason)

    if s in ("filter_first", "vector_first"):
        if not (has_pred and has_sim):
            raise QueryError(f"'.set strategy {s}' requires both a WHERE clause and a SIMILAR TO clause")
        return PlanChoice(s, reason)

    raise QueryError(f"unknown strategy {s!r}")
