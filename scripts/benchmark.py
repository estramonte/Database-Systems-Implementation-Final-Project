#!/usr/bin/env python3
"""Evaluation. Runs the five required workloads at three scale checkpoints
(5k, 10k and 25k real iNaturalist images -- nested subsets of one fetched
pool -- plus the same 2,267 Xeno-canto clips at every scale) and writes
every number to results/ -- CSVs, plots, and results/summary.md. Nothing
in results/ is hand-typed; re-run this script to regenerate all of it.

Each checkpoint's catalog must already exist (`scripts/ingest.py --scale
all`); the benchmark opens it read-only, except that it rebuilds the ANN
indexes in-process to measure their construction time. Workloads are
image-only.
"""

import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mmdb.config import (
    HYBRID_SELECTIVITY_THRESHOLD, MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE, RESULTS_DIR, SCALES, SCALES_DIR,
)
from mmdb.engine import Engine
from mmdb.query.ast import FindQuery, Predicate, SimilarToFile
from mmdb.query.planner import plan_find
from mmdb.query.runner import embed_file, run_query, run_planned_find
from mmdb.vectorsearch.ann import CONFIGS
from scripts.download_data import HOLDOUT_IMAGE_DIR, INAT_SELECTION, read_json

SCALE_LABELS = list(SCALES)  # ["5k", "10k", "25k"]
# Workloads 2 and 5 are broken out per taxon_group value. These seven span
# image selectivities of roughly 0.5% to 34%. Protozoa (7 images at 25k,
# 1 at 5k) is deliberately excluded: too few rows for a stable latency.
TAXON_GROUPS = ["Amphibia", "Actinopterygii", "Mammalia", "Mollusca", "Insecta", "Aves", "Plantae"]
N_QUERIES = 120  # point lookups (workload 1)
N_QUERIES_PER_GROUP = 100  # structured queries per taxon_group (workload 2)
THRESHOLD_SEED = 20261215
WARMUP = 1
K = 10


# -- small helpers -----------------------------------------------------------

def p50(values):
    return float(np.percentile(values, 50)) if values else float("nan")


def p95(values):
    return float(np.percentile(values, 95)) if values else float("nan")


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv_numeric(path: str) -> list[dict]:
    """Read a CSV this script wrote, coercing int/float-looking strings
    back to numbers (so a saved CSV can be fed straight back into
    make_plots()/write_summary() without rerunning the workload)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = int(value)
            except ValueError:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return total


def run_warm(query_texts: list[str], engine) -> list:
    """Latency measured warm: the buffer pool is never cleared, so later
    queries benefit from earlier ones' cached pages, as in real use."""
    results = [run_query(q, engine) for q in query_texts]
    return results[WARMUP:]


def run_cold(query_texts: list[str], engine) -> list:
    """Page counts measured cold: the pool is cleared before each query so
    its page cost is isolated from any other query's caching effects."""
    results = []
    for q in query_texts:
        engine.bp.clear()
        engine.bp.reset_stats()
        results.append(run_query(q, engine))
    return results[WARMUP:]


def holdout_files(holdout_dir: str, n: int) -> list[str]:
    names = sorted(os.listdir(holdout_dir))[:n]
    return [os.path.join(holdout_dir, n_) for n_ in names]


def embed_once(files: list[str], media_type: str, engine) -> dict[str, tuple]:
    """Embed each file exactly once (CPU CLIP/MFCC inference is the slow
    part of this benchmark, and the same held-out files in queries/image/
    are reused across workloads 3/4/5 and across strategies within each). Returns
    {path: (vector, embedding_ms)}."""
    return {f: embed_file(f, media_type, engine) for f in files}


def make_similarity_query(media_type: str, path: str, predicates: list[Predicate], limit: int) -> FindQuery:
    return FindQuery(media_type=media_type, predicates=predicates, similar_to=SimilarToFile(path=path), limit=limit)


def run_planned_warm(queries: list[FindQuery], cache: dict, plan, engine) -> list:
    results = [run_planned_find(q, engine, plan, *cache[q.similar_to.path]) for q in queries]
    return results[WARMUP:]


def run_planned_cold(queries: list[FindQuery], cache: dict, plan, engine) -> list:
    results = []
    for q in queries:
        engine.bp.clear()
        engine.bp.reset_stats()
        results.append(run_planned_find(q, engine, plan, *cache[q.similar_to.path]))
    return results[WARMUP:]


# -- dataset stats ------------------------------------------------------------

def scale_dir(scale_label: str) -> str:
    return os.path.join(SCALES_DIR, scale_label)


def open_scale(scale_label: str) -> Engine:
    d = scale_dir(scale_label)
    if not os.path.exists(os.path.join(d, "COMPLETE")):
        sys.exit(f"no complete catalog at {d}; run: python scripts/ingest.py --scale {scale_label}")
    return Engine(catalog_dir=os.path.join(d, "catalog"), index_dir=os.path.join(d, "indexes"))


def collect_dataset_stats(engine: Engine, scale_label: str, ann_build_times: dict) -> dict:
    """Measured sizes for this checkpoint, merged with the ingest-time
    facts recorded in data/scales/<scale>/dataset_stats.json (per-group
    counts, audio clips excluded for length, download replacements)."""
    catalog = engine.catalog
    live = list(catalog.scan_live())
    ingest_stats = read_json(os.path.join(scale_dir(scale_label), "dataset_stats.json"))
    index_sizes = {fname: os.path.getsize(os.path.join(engine.index_dir, fname))
                   for fname in sorted(os.listdir(engine.index_dir))}
    stats = {
        "scale_label": scale_label,
        "total_objects": catalog.count(),
        "image_count": catalog.value_counts["media_type"].get("image", 0),
        "audio_count": catalog.value_counts["media_type"].get("audio", 0),
        "embedding_count": catalog.vector_stores[MEDIA_TYPE_IMAGE].count
        + catalog.vector_stores[MEDIA_TYPE_AUDIO].count,
        "metadata_bytes": sum(len(json.dumps(r.metadata)) for r in live),
        "catalog_storage_bytes": dir_size_bytes(engine.catalog_dir),
        "media_storage_bytes": sum(r.size for r in live),
        "index_storage_bytes": dir_size_bytes(engine.index_dir),
        "process_rss_bytes": psutil.Process(os.getpid()).memory_info().rss,
        "audio_reported_by_api": ingest_stats["audio_reported_by_api"],
        "audio_excluded_over_60s": ingest_stats["audio_excluded_over_60s"],
        "audio_download_failures": ingest_stats["audio_download_failures"],
        "image_download_replacements": ingest_stats["image_download_replacements"],
        "held_out_images": ingest_stats["held_out"]["image"],
        "held_out_audio": ingest_stats["held_out"]["audio"],
    }
    for media in ("image", "audio"):
        for group, n in sorted(ingest_stats["taxon_group_counts"][media].items()):
            stats[f"{media}_taxon_{group}"] = n
    for label, seconds in ann_build_times.items():
        stats[f"ann_build_seconds_{label}"] = seconds
    for fname, size in index_sizes.items():
        stats[f"index_size_bytes_{fname}"] = size
    return stats


def align_columns(rows: list[dict]) -> list[dict]:
    """Same columns in every row (a group can be absent at one scale)."""
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    return [{k: r.get(k, 0) for k in keys} for r in rows]


# -- workload 1: point lookup -------------------------------------------------

def workload_point_lookup(engine: Engine, scale_label: str, live_ids: list[int]) -> list[dict]:
    sample = live_ids[:N_QUERIES]
    queries = [f"GET {oid}" for oid in sample]
    rows = []
    for method in ["index", "scan"]:
        engine.set_strategy(method)
        warm = run_warm(queries, engine)
        cold = run_cold(queries, engine)
        rows.append({
            "scale_label": scale_label, "method": method,
            "p50_ms": p50([r.latency_ms for r in warm]), "p95_ms": p95([r.latency_ms for r in warm]),
            "p50_page_requests_cold": p50([r.page_requests for r in cold]),
            "p95_page_requests_cold": p95([r.page_requests for r in cold]),
            "n_queries": len(sample),
        })
    engine.set_strategy("auto")
    return rows


# -- workload 2: structured metadata query -----------------------------------

def fixed_timestamp_thresholds() -> list[int]:
    """N_QUERIES_PER_GROUP fixed `timestamp >=` thresholds, the same at
    every scale and for every taxon_group, so the only things that vary
    between rows in workload 2's output are taxon_group (selectivity) and
    corpus size. Each threshold is a quantile of the observation
    timestamps of the full 25k image pool, at a quantile level drawn
    uniformly at random (fixed seed) -- so the time window keeps, on
    average, half of a group's rows, and the thresholds follow the real
    (recent-heavy) distribution of observation dates."""
    sel = read_json(INAT_SELECTION)
    ts = np.array([sel["records"][str(o)]["timestamp"] for o in sel["order"][:SCALES[SCALE_LABELS[-1]]]])
    levels = np.random.default_rng(THRESHOLD_SEED).uniform(0.0, 1.0, size=N_QUERIES_PER_GROUP)
    return [int(t) for t in np.quantile(ts, levels)]


def group_selectivity(engine: Engine, group: str) -> float:
    total_images = engine.catalog.value_counts["media_type"].get("image", 0) or 1
    return engine.catalog.value_counts_by_media["image"].get("taxon_group", {}).get(group, 0) / total_images


def workload_structured_query(engine: Engine, scale_label: str) -> list[dict]:
    """Index vs. scan, broken out per taxon_group value (selectivity), with
    the same fixed timestamp thresholds reused for every group and at
    every scale checkpoint."""
    thresholds = fixed_timestamp_thresholds()
    rows = []
    for group in TAXON_GROUPS:
        selectivity = group_selectivity(engine, group)
        queries = [f"FIND IMAGE WHERE taxon_group = '{group}' AND timestamp >= {t} LIMIT 100" for t in thresholds]
        for method in ["index", "scan"]:
            engine.set_strategy(method)
            warm = run_warm(queries, engine)
            cold = run_cold(queries, engine)
            rows.append({
                "scale_label": scale_label, "taxon_group": group, "selectivity": selectivity, "method": method,
                "p50_ms": p50([r.latency_ms for r in warm]), "p95_ms": p95([r.latency_ms for r in warm]),
                "p50_page_requests_cold": p50([r.page_requests for r in cold]),
                "p95_page_requests_cold": p95([r.page_requests for r in cold]),
                "n_queries": len(queries),
            })
    engine.set_strategy("auto")
    return rows


# -- workload 3: exact similarity search --------------------------------------

def workload_exact_similarity(engine: Engine, scale_label: str, files: list[str], cache: dict) -> list[dict]:
    queries = [make_similarity_query("image", f, [], K) for f in files]
    engine.set_strategy("exact")
    plan = plan_find(queries[0], engine)
    warm = run_planned_warm(queries, cache, plan, engine)
    cold = run_planned_cold(queries, cache, plan, engine)
    return [{
        "scale_label": scale_label,
        "p50_ms": p50([r.latency_ms for r in warm]), "p95_ms": p95([r.latency_ms for r in warm]),
        "p50_embedding_ms": p50([cache[f][1] for f in files]),
        "p50_candidates_examined": p50([r.candidates_examined for r in warm]),
        "p50_page_requests_cold": p50([r.page_requests for r in cold]),
        "n_queries": len(queries),
    }]


# -- workload 4: approximate similarity search (ANN vs exact) ----------------

def workload_ann_vs_exact(engine: Engine, scale_label: str, files: list[str], cache: dict) -> list[dict]:
    rows = []
    queries = [make_similarity_query("image", f, [], K) for f in files]

    engine.set_strategy("exact")
    exact_plan = plan_find(queries[0], engine)
    exact_results = run_planned_warm(queries, cache, exact_plan, engine)
    exact_sets = [set(r["object_id"] for r in res.rows) for res in exact_results]

    for config_name in CONFIGS:
        engine.set_ann_config(config_name)
        engine.set_strategy("ann")
        ann_plan = plan_find(queries[0], engine)
        warm = run_planned_warm(queries, cache, ann_plan, engine)
        cold = run_planned_cold(queries, cache, ann_plan, engine)

        recalls = []
        for exact_set, ann_result in zip(exact_sets, warm):
            ann_set = set(r["object_id"] for r in ann_result.rows)
            recalls.append(len(exact_set & ann_set) / max(len(exact_set), 1))

        rows.append({
            "scale_label": scale_label, "config": config_name,
            "p50_ms": p50([r.latency_ms for r in warm]), "p95_ms": p95([r.latency_ms for r in warm]),
            "recall_at_10": float(np.mean(recalls)) if recalls else float("nan"),
            "p50_page_requests_cold": p50([r.page_requests for r in cold]),
            "n_queries": len(warm),
        })
    engine.set_strategy("auto")
    return rows


# -- workload 5: hybrid query --------------------------------------------------

def workload_hybrid(engine: Engine, scale_label: str, files: list[str], cache: dict) -> list[dict]:
    rows = []
    for group in TAXON_GROUPS:
        selectivity = group_selectivity(engine, group)
        predicates = [Predicate(field="taxon_group", op="=", value=group)]
        queries = [make_similarity_query("image", f, predicates, K) for f in files]

        # Reference: filter_first is exact (metadata filter, then exhaustive
        # similarity on the survivors), so it doubles as the "ground truth
        # filtered" result set that vector_first's recall is measured against.
        engine.set_strategy("filter_first")
        ff_plan = plan_find(queries[0], engine)
        exact_reference = run_planned_warm(queries, cache, ff_plan, engine)
        reference_sets = [set(r["object_id"] for r in res.rows) for res in exact_reference]

        for strategy in ["filter_first", "vector_first"]:
            engine.set_strategy(strategy)
            plan = plan_find(queries[0], engine)
            warm = run_planned_warm(queries, cache, plan, engine)
            cold = run_planned_cold(queries, cache, plan, engine)
            recalls = []
            short_count = 0
            for ref_set, res in zip(reference_sets, warm):
                got = set(r["object_id"] for r in res.rows)
                recalls.append(len(ref_set & got) / max(len(ref_set), 1))
                if len(res.rows) < K:
                    short_count += 1
            rows.append({
                "scale_label": scale_label, "taxon_group": group, "selectivity": selectivity,
                "strategy": strategy,
                "p50_ms": p50([r.latency_ms for r in warm]), "p95_ms": p95([r.latency_ms for r in warm]),
                "recall_at_10": float(np.mean(recalls)) if recalls else float("nan"),
                "pct_fewer_than_k": short_count / max(len(warm), 1),
                "p50_page_requests_cold": p50([r.page_requests for r in cold]),
                "n_queries": len(warm),
            })
    engine.set_strategy("auto")
    return rows


# -- environment info ----------------------------------------------------------

def collect_environment() -> dict:
    import importlib.metadata
    import librosa
    import sentence_transformers
    import torch
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "total_memory_bytes": psutil.virtual_memory().total,
        "numpy_version": np.__version__,
        "hnswlib_version": importlib.metadata.version("hnswlib"),
        "librosa_version": librosa.__version__,
        "sentence_transformers_version": sentence_transformers.__version__,
        "torch_version": torch.__version__,
    }


# -- top-level orchestration ---------------------------------------------------

def load_results() -> dict:
    names = {
        "stats": "dataset_stats.csv", "wl1": "workload1_point_lookup.csv",
        "wl2": "workload2_structured_query.csv", "wl3": "workload3_exact_similarity.csv",
        "wl4": "workload4_ann_vs_exact.csv", "wl5": "workload5_hybrid.csv",
    }
    return {k: read_csv_numeric(os.path.join(RESULTS_DIR, v)) for k, v in names.items()}


def run_workload2_only() -> None:
    """Rerun only workload 2 against the existing scale catalogs (read-only),
    then regenerate the plots and summary from the other workloads' CSVs."""
    all_wl2: list[dict] = []
    for scale_label in SCALE_LABELS:
        print(f"=== scale checkpoint: {scale_label} (workload 2 only) ===")
        engine = open_scale(scale_label)
        try:
            all_wl2 += workload_structured_query(engine, scale_label)
        finally:
            engine.close()
        write_csv(os.path.join(RESULTS_DIR, "workload2_structured_query.csv"), all_wl2)
    r = load_results()
    make_plots(r["wl1"], all_wl2, r["wl4"], r["wl5"])
    write_summary(r["stats"], r["wl1"], all_wl2, r["wl3"], r["wl4"], r["wl5"])
    print("workload 2 rerun complete.")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "environment.json"), "w") as f:
        json.dump(collect_environment(), f, indent=2)

    files = holdout_files(HOLDOUT_IMAGE_DIR, N_QUERIES)
    if not files:
        sys.exit("no held-out query images in queries/image; run scripts/download_data.py first")
    rng = np.random.default_rng(999)

    all_dataset_stats = []
    all_wl1, all_wl2, all_wl3, all_wl4, all_wl5 = [], [], [], [], []
    for scale_label in SCALE_LABELS:
        print(f"=== scale checkpoint: {scale_label} ===", flush=True)
        engine = open_scale(scale_label)
        try:
            print("  building ANN indexes (timed)...", flush=True)
            ann_build_times = engine.build_ann_indexes()

            print("  collecting dataset stats...", flush=True)
            all_dataset_stats.append(collect_dataset_stats(engine, scale_label, ann_build_times))

            live_ids = [engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, r)
                        for r in engine.catalog.live_vector_rows(MEDIA_TYPE_IMAGE)]
            rng.shuffle(live_ids)

            print("  workload 1: point lookup...", flush=True)
            all_wl1 += workload_point_lookup(engine, scale_label, live_ids)
            print("  workload 2: structured metadata query...", flush=True)
            all_wl2 += workload_structured_query(engine, scale_label)

            print(f"  embedding {len(files)} held-out query images once for workloads 3/4/5...", flush=True)
            cache = embed_once(files, "image", engine)

            print("  workload 3: exact similarity search...", flush=True)
            all_wl3 += workload_exact_similarity(engine, scale_label, files, cache)
            print("  workload 4: ANN vs exact...", flush=True)
            all_wl4 += workload_ann_vs_exact(engine, scale_label, files, cache)
            print("  workload 5: hybrid query...", flush=True)
            all_wl5 += workload_hybrid(engine, scale_label, files, cache)
        finally:
            engine.close()

        write_csv(os.path.join(RESULTS_DIR, "dataset_stats.csv"), align_columns(all_dataset_stats))
        write_csv(os.path.join(RESULTS_DIR, "workload1_point_lookup.csv"), all_wl1)
        write_csv(os.path.join(RESULTS_DIR, "workload2_structured_query.csv"), all_wl2)
        write_csv(os.path.join(RESULTS_DIR, "workload3_exact_similarity.csv"), all_wl3)
        write_csv(os.path.join(RESULTS_DIR, "workload4_ann_vs_exact.csv"), all_wl4)
        write_csv(os.path.join(RESULTS_DIR, "workload5_hybrid.csv"), all_wl5)
        print(f"  checkpoint {scale_label} done, results written so far.", flush=True)

    stats = align_columns(all_dataset_stats)
    make_plots(all_wl1, all_wl2, all_wl4, all_wl5)
    write_summary(stats, all_wl1, all_wl2, all_wl3, all_wl4, all_wl5)
    print("benchmark complete.")


# -- plots, summary ----------------------------------------------------------------

def _scales_in(rows):
    return sorted({r["scale_label"] for r in rows}, key=SCALE_LABELS.index)


def make_plots(wl1, wl2, wl4, wl5) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in ["index", "scan"]:
        rows = [r for r in wl1 if r["method"] == method]
        ax.plot([r["scale_label"] for r in rows], [r["p50_ms"] for r in rows], marker="o", label=method)
    ax.set_title("Workload 1: point lookup, p50 latency")
    ax.set_xlabel("scale (images)")
    ax.set_ylabel("latency (ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "workload1_latency.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for config in CONFIGS:
        rows = [r for r in wl4 if r["config"] == config]
        ax.plot([r["scale_label"] for r in rows], [r["recall_at_10"] for r in rows], marker="o", label=f"ANN {config}")
    ax.set_title("Workload 4: ANN Recall@10 vs exact")
    ax.set_xlabel("scale (images)")
    ax.set_ylabel("recall@10")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "workload4_recall.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    scales_present = _scales_in(wl5)
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(scales_present)))
    for scale_label, color in zip(scales_present, colors):
        for strategy, linestyle in [("filter_first", "-"), ("vector_first", "--")]:
            rows = sorted(
                [r for r in wl5 if r["strategy"] == strategy and r["scale_label"] == scale_label],
                key=lambda r: r["selectivity"],
            )
            ax.plot([r["selectivity"] for r in rows], [r["p50_ms"] for r in rows], marker="o",
                    linestyle=linestyle, color=color, label=f"{scale_label} {strategy}")
    ax.axvline(HYBRID_SELECTIVITY_THRESHOLD, color="gray", linestyle=":",
               label=f"planner threshold ({HYBRID_SELECTIVITY_THRESHOLD})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Workload 5: hybrid strategy p50 latency vs. taxon_group selectivity\n"
                 "(solid = filter-first, dashed = vector-first, one color per scale)")
    ax.set_xlabel("selectivity (fraction of images in the taxon_group)")
    ax.set_ylabel("p50 latency (ms, log scale)")
    ax.legend(fontsize=7, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "workload5_hybrid.png"))
    plt.close(fig)

    largest = SCALE_LABELS[-1]
    at_largest = sorted([r for r in wl2 if r["scale_label"] == largest], key=lambda r: r["selectivity"])
    if at_largest:
        fig, ax = plt.subplots(figsize=(7, 5))
        for method, marker, color in [("index", "o", "tab:blue"), ("scan", "s", "tab:orange")]:
            rows = [r for r in at_largest if r["method"] == method]
            ax.plot([r["selectivity"] for r in rows], [r["p50_page_requests_cold"] for r in rows],
                    marker=marker, color=color, label=method)
            if method == "index":  # scan is a flat reference line; labeling it too just overlaps
                for r in rows:
                    ax.annotate(r["taxon_group"], (r["selectivity"], r["p50_page_requests_cold"]),
                                fontsize=7, textcoords="offset points", xytext=(4, 6))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"Workload 2 @ {largest}: index vs. scan cold page requests\nvs. taxon_group selectivity")
        ax.set_xlabel("selectivity (fraction of images in the taxon_group)")
        ax.set_ylabel("p50 cold page requests (log scale)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "workload2_page_requests_vs_selectivity.png"))
        plt.close(fig)


def write_summary(dataset_stats, wl1, wl2, wl3, wl4, wl5) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lines = ["# Results Summary", ""]
    lines.append("Generated entirely by `scripts/benchmark.py`; see `results/*.csv` for raw numbers "
                 "and `results/environment.json` for hardware/software versions. All objects are real "
                 "(iNaturalist photos, Xeno-canto clips); the image checkpoints are nested subsets of "
                 "one fetched pool, and the audio set is the same at every checkpoint. Workloads are "
                 "image-only.")
    lines.append("")
    lines.append("## Dataset at each scale checkpoint")
    lines.append("")
    lines.append("| scale | total objects | images | audio | embeddings | metadata (KB) | storage (MB) | "
                 "audio clips excluded (> 60 s) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in dataset_stats:
        storage_mb = (s["catalog_storage_bytes"] + s["media_storage_bytes"] + s["index_storage_bytes"]) / 1e6
        lines.append(
            f"| {s['scale_label']} | {s['total_objects']} | {s['image_count']} | {s['audio_count']} | "
            f"{s['embedding_count']} | {s['metadata_bytes'] / 1e3:.1f} | {storage_mb:.1f} | "
            f"{s['audio_excluded_over_60s']} |"
        )

    lines.append("")
    lines.append("## Section 12 results table (exact scan / ANN A / ANN B / filter-first / vector-first)")
    lines.append("")
    lines.append("| scale | method | p50 (ms) | p95 (ms) | Recall@10 | notes |")
    lines.append("|---|---|---|---|---|---|")
    for r in wl3:
        lines.append(f"| {r['scale_label']} | Exact scan | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | 1.000 | "
                     f"baseline, {r['p50_candidates_examined']:.0f} candidates examined |")
    for r in wl4:
        lines.append(f"| {r['scale_label']} | ANN config {r['config']} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
                     f"{r['recall_at_10']:.3f} | vs. exact |")
    for r in wl5:
        lines.append(f"| {r['scale_label']} | {r['strategy']} (taxon_group={r['taxon_group']}) | "
                     f"{r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['recall_at_10']:.3f} | "
                     f"selectivity={r['selectivity']:.4f}, {r['pct_fewer_than_k']*100:.1f}% returned <k |")

    lines.append("")
    lines.append("## Workload 1: indexed vs. full scan (point lookup)")
    lines.append("")
    lines.append("| scale | method | p50 (ms) | p95 (ms) | p50 cold page requests |")
    lines.append("|---|---|---|---|---|")
    for r in wl1:
        lines.append(f"| {r['scale_label']} | {r['method']} | {r['p50_ms']:.3f} | "
                     f"{r['p95_ms']:.3f} | {r['p50_page_requests_cold']:.1f} |")

    lines.append("")
    lines.append("## Workload 2: indexed vs. full scan, per taxon_group (structured query)")
    lines.append("")
    lines.append(f"`FIND IMAGE WHERE taxon_group = <g> AND timestamp >= <t> LIMIT 100`. The same "
                 f"{N_QUERIES_PER_GROUP} thresholds `t` (quantiles of the 25k pool's observation "
                 f"timestamps at fixed-seed random levels) are reused for every group and at every "
                 f"scale -- only taxon_group (selectivity) and corpus size vary.")
    lines.append("")
    lines.append("| scale | taxon_group | selectivity | method | p50 (ms) | p95 (ms) | p50 cold page requests |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in sorted(wl2, key=lambda r: (SCALE_LABELS.index(r["scale_label"]), r["selectivity"], r["method"])):
        lines.append(f"| {r['scale_label']} | {r['taxon_group']} | {r['selectivity']:.4f} | {r['method']} | "
                     f"{r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p50_page_requests_cold']:.1f} |")

    lines.append("")
    lines.append("See `results/workload5_hybrid.png` for the filter-first/vector-first crossover and "
                 "`results/workload4_recall.png` for ANN recall across scales.")

    lines += observations(wl1, wl2, wl5)

    with open(os.path.join(RESULTS_DIR, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def compute_per_row_cost(wl3: list[dict], wl5: list[dict], stats: list[dict]) -> list[dict]:
    """Microseconds per row actually processed, exact scan vs. filter-
    first: isolates whether the hybrid crossover is driven by vector math
    or by per-row metadata materialization (see DECISIONS.md). Pure
    post-processing of workload3/workload5/dataset_stats -- no rerun, no
    database access."""
    image_count_by_scale = {s["scale_label"]: s["image_count"] for s in stats}
    rows = []
    for r in wl3:
        us_per_row = r["p50_ms"] * 1000 / r["p50_candidates_examined"]
        rows.append({
            "scale_label": r["scale_label"], "method": "exact_scan", "taxon_group": "",
            "surviving_rows": r["p50_candidates_examined"], "us_per_row": us_per_row,
        })
    for r in wl5:
        if r["strategy"] != "filter_first":
            continue
        surviving = round(r["selectivity"] * image_count_by_scale[r["scale_label"]])
        if surviving < 20:  # tiny-N: fixed per-query overhead dominates, not a per-row rate
            continue
        us_per_row = r["p50_ms"] * 1000 / surviving
        rows.append({
            "scale_label": r["scale_label"], "method": "filter_first", "taxon_group": r["taxon_group"],
            "surviving_rows": surviving, "us_per_row": us_per_row,
        })
    return rows


def hybrid_bracket(wl5: list[dict], scale: str):
    """(last group where filter_first's p50 beats vector_first's, first group
    after it where vector_first wins), ordered by selectivity, at one scale.
    Each element is (group, selectivity) or None."""
    ff = {r["taxon_group"]: r for r in wl5 if r["scale_label"] == scale and r["strategy"] == "filter_first"}
    vf = {r["taxon_group"]: r for r in wl5 if r["scale_label"] == scale and r["strategy"] == "vector_first"}
    ordered = sorted(ff, key=lambda g: ff[g]["selectivity"])
    last_ff, first_vf = None, None
    for g in ordered:
        if ff[g]["p50_ms"] <= vf[g]["p50_ms"]:
            if first_vf is None:
                last_ff = (g, ff[g]["selectivity"])
        elif first_vf is None:
            first_vf = (g, ff[g]["selectivity"])
    winners = ["ff" if ff[g]["p50_ms"] <= vf[g]["p50_ms"] else "vf" for g in ordered]
    monotone = winners == sorted(winners)  # all ff then all vf
    return last_ff, first_vf, monotone


def observations(wl1, wl2, wl5) -> list[str]:
    """Numbers here are pulled straight from wl1/wl2/wl5 -- this just calls
    out findings that are easy to miss by eyeballing the full tables."""
    lines = ["", "## Observations"]

    lines.append("")
    lines.append("**Hybrid crossover bracket (workload 5).** Per scale, ordered by selectivity: the "
                 "highest-selectivity group where filter-first's p50 is no worse than vector-first's, "
                 "and the next group, where vector-first wins:")
    for scale in _scales_in(wl5):
        last_ff, first_vf, monotone = hybrid_bracket(wl5, scale)
        note = "" if monotone else " (winners are not monotone in selectivity at this scale)"
        if last_ff and first_vf:
            lines.append(f"- {scale}: filter-first wins through `{last_ff[0]}` ({last_ff[1]:.4f}), "
                         f"vector-first wins from `{first_vf[0]}` ({first_vf[1]:.4f}) -- crossover "
                         f"bracketed in ({last_ff[1]:.4f}, {first_vf[1]:.4f}]{note}")
        elif last_ff:
            lines.append(f"- {scale}: filter-first wins at every group tested (up to {last_ff[1]:.4f}){note}")
        elif first_vf:
            lines.append(f"- {scale}: vector-first wins at every group tested (from {first_vf[1]:.4f}){note}")

    lines.append("")
    lines.append("**Index vs. scan cold page requests (workload 2), per taxon_group:**")
    for scale in _scales_in(wl2):
        at_scale = [r for r in wl2 if r["scale_label"] == scale]
        for g in sorted(TAXON_GROUPS, key=lambda g: next(
                r["selectivity"] for r in at_scale if r["taxon_group"] == g and r["method"] == "index")):
            idx = next(r for r in at_scale if r["taxon_group"] == g and r["method"] == "index")
            scan = next(r for r in at_scale if r["taxon_group"] == g and r["method"] == "scan")
            idx_pages, scan_pages = idx["p50_page_requests_cold"], scan["p50_page_requests_cold"]
            marker = "index wins" if idx_pages < scan_pages else "scan wins"
            lines.append(f"- {scale}, `{g}` (selectivity={idx['selectivity']:.4f}): index "
                         f"{idx_pages:.0f} pages, scan {scan_pages:.0f} pages -- {marker}")

    lines.append("")
    lines.append("**Selectivity below which the index reads fewer pages than the scan (workload 2):**")
    n_lat_index_wins, n_cells = 0, 0
    for scale in _scales_in(wl2):
        at_scale = [r for r in wl2 if r["scale_label"] == scale]
        last_index_wins, first_scan_wins = None, None
        for g in sorted(TAXON_GROUPS, key=lambda g: next(
                r["selectivity"] for r in at_scale if r["taxon_group"] == g and r["method"] == "index")):
            idx = next(r for r in at_scale if r["taxon_group"] == g and r["method"] == "index")
            scan = next(r for r in at_scale if r["taxon_group"] == g and r["method"] == "scan")
            n_cells += 1
            n_lat_index_wins += idx["p50_ms"] < scan["p50_ms"]
            if idx["p50_page_requests_cold"] < scan["p50_page_requests_cold"]:
                if first_scan_wins is None:
                    last_index_wins = (g, idx["selectivity"])
            elif first_scan_wins is None:
                first_scan_wins = (g, idx["selectivity"])
        if last_index_wins and first_scan_wins:
            lines.append(f"- {scale}: index wins through `{last_index_wins[0]}` "
                         f"(selectivity={last_index_wins[1]:.4f}), scan wins from `{first_scan_wins[0]}` "
                         f"(selectivity={first_scan_wins[1]:.4f}) -- crossover bracketed in "
                         f"({last_index_wins[1]:.4f}, {first_scan_wins[1]:.4f}]")
        elif last_index_wins:
            lines.append(f"- {scale}: index wins at every group tested (up to selectivity="
                         f"{last_index_wins[1]:.4f})")
        elif first_scan_wins:
            lines.append(f"- {scale}: scan wins at every group tested (selectivity >= "
                         f"{first_scan_wins[1]:.4f})")
    lines.append(
        f"Index p50 latency was lower than scan's in {n_lat_index_wins} of {n_cells} (group, scale) "
        "cells. LIMIT is never pushed into either plan (`mmdb/query/executor.py:_metadata_candidates` "
        "fetches and JSON-deserializes every predicate-matching row before truncating to LIMIT), so cost "
        "tracks predicate selectivity x corpus size, not the requested result count. The composite index "
        "is not clustered with the heap, so RIDs returned in (media_type, taxon_group, timestamp) order "
        "touch heap pages in close to random order. See `results/workload2_page_requests_vs_selectivity.png`."
    )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload2-only", action="store_true",
                        help="rerun only workload 2 (structured query) against the existing scale "
                             "catalogs, leaving every other workload's results untouched")
    parser.add_argument("--per-row-cost-only", action="store_true",
                        help="recompute results/per_row_cost.csv from the existing "
                             "workload3/workload5/dataset_stats CSVs -- no database access, no rerun")
    args = parser.parse_args()
    if args.workload2_only:
        run_workload2_only()
    elif args.per_row_cost_only:
        r = load_results()
        rows = compute_per_row_cost(r["wl3"], r["wl5"], r["stats"])
        write_csv(os.path.join(RESULTS_DIR, "per_row_cost.csv"), rows)
        print(f"wrote results/per_row_cost.csv ({len(rows)} rows)")
    else:
        main()
