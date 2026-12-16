#!/usr/bin/env python3
"""Stage 5 evaluation. Runs the five required workloads at four scale
checkpoints (real-only "~7k", 25k, 50k, 100k objects) and writes every
number to results/ -- CSVs, plots, and results/summary.md. Nothing in
results/ is hand-typed; re-run this script to regenerate all of it.
"""

import argparse
import csv
import json
import os
import platform
import shutil
import sys
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mmdb.config import (
    DATA_DIR, HYBRID_SELECTIVITY_THRESHOLD, MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE, RESULTS_DIR,
)
from mmdb.engine import Engine
from mmdb.query.ast import FindQuery, Predicate, SimilarToFile
from mmdb.query.planner import plan_find
from mmdb.query.runner import embed_file, run_query, run_planned_find
from mmdb.vectorsearch.ann import CONFIGS
from scripts.download_data import HOLDOUT_AUDIO_DIR, HOLDOUT_IMAGE_DIR, main as download_main
from scripts.ingest import (
    CAMERAS, ingest_real_audio, ingest_real_images, ingest_synthetic_images,
)

SCALE_LABELS = ["7k", "25k", "50k", "100k"]
SCALE_TARGETS = [None, 25_000, 50_000, 100_000]
N_QUERIES = 120
N_QUERIES_PER_CAMERA = 100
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
    part of this benchmark, and the same ~120 held-out files are reused
    across workloads 3/4/5 and across strategies within each). Returns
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

def collect_dataset_stats(engine: Engine, scale_label: str, ann_build_times: dict) -> dict:
    catalog = engine.catalog
    image_count = catalog.value_counts["media_type"].get("image", 0)
    audio_count = catalog.value_counts["media_type"].get("audio", 0)
    synthetic_count = sum(1 for r in catalog.scan_live() if r.is_synthetic)
    embedding_count = catalog.vector_stores[MEDIA_TYPE_IMAGE].count + catalog.vector_stores[MEDIA_TYPE_AUDIO].count
    metadata_bytes = sum(len(json.dumps(r.metadata)) for r in catalog.scan_live())

    index_sizes = {}
    for fname in os.listdir(engine.index_dir):
        index_sizes[fname] = os.path.getsize(os.path.join(engine.index_dir, fname))

    stats = {
        "scale_label": scale_label,
        "total_objects": catalog.count(),
        "image_count": image_count,
        "audio_count": audio_count,
        "synthetic_image_count": synthetic_count,
        "embedding_count": embedding_count,
        "metadata_bytes": metadata_bytes,
        "catalog_storage_bytes": dir_size_bytes(engine.catalog_dir),
        "media_storage_bytes": dir_size_bytes(os.path.join(DATA_DIR, "media")),
        "index_storage_bytes": dir_size_bytes(engine.index_dir),
        "process_rss_bytes": psutil.Process(os.getpid()).memory_info().rss,
    }
    for label, seconds in ann_build_times.items():
        stats[f"ann_build_seconds_{label}"] = seconds
    for fname, size in index_sizes.items():
        stats[f"index_size_bytes_{fname}"] = size
    return stats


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
    """N_QUERIES_PER_CAMERA fixed thresholds, independent of scale and
    camera: the same timestamp ranges are tested for every camera at
    every scale checkpoint, so the only things that vary between rows in
    workload 2's output are camera (selectivity) and corpus size."""
    local_rng = np.random.default_rng(20261215)
    return [int(local_rng.integers(1_700_000_000, 1_798_000_000)) for _ in range(N_QUERIES_PER_CAMERA)]


def workload_structured_query(engine: Engine, scale_label: str) -> list[dict]:
    """Index vs. scan, broken out per camera value (selectivity), with
    the same N_QUERIES_PER_CAMERA fixed timestamp thresholds reused for
    every camera and at every scale checkpoint -- see DECISIONS.md,
    "Workload 2 query generation: per-camera breakdown"."""
    thresholds = fixed_timestamp_thresholds()
    total_images = engine.catalog.value_counts["media_type"].get("image", 0) or 1

    rows = []
    for camera in CAMERAS:
        selectivity = engine.catalog.value_counts.get("camera", {}).get(camera, 0) / total_images
        queries = [f"FIND IMAGE WHERE camera = '{camera}' AND timestamp >= {t} LIMIT 100" for t in thresholds]
        for method in ["index", "scan"]:
            engine.set_strategy(method)
            warm = run_warm(queries, engine)
            cold = run_cold(queries, engine)
            rows.append({
                "scale_label": scale_label, "camera": camera, "selectivity": selectivity, "method": method,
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
    total_images = engine.catalog.value_counts["media_type"].get("image", 0) or 1
    rows = []

    for camera in CAMERAS:
        selectivity = engine.catalog.value_counts.get("camera", {}).get(camera, 0) / total_images
        predicates = [Predicate(field="camera", op="=", value=camera)]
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
                "scale_label": scale_label, "camera": camera, "selectivity": selectivity,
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

def run_workload2_only() -> None:
    """Rerun workload 2 alone, at all four scale checkpoints, now that
    workload_structured_query() draws one fixed query set instead of
    continuing a shared RNG across checkpoints (see DECISIONS.md). Uses a
    scratch data directory so the real data/catalog, data/indexes (and
    every other workload's already-written CSV) are untouched. No ANN
    index is built -- workload 2 never does a similarity search."""
    scratch_catalog = os.path.join(DATA_DIR, "scratch_wl2_catalog")
    scratch_index = os.path.join(DATA_DIR, "scratch_wl2_indexes")
    for d in (scratch_catalog, scratch_index):
        shutil.rmtree(d, ignore_errors=True)

    if not os.path.isdir(HOLDOUT_IMAGE_DIR):
        download_main()

    engine = Engine(catalog_dir=scratch_catalog, index_dir=scratch_index)
    all_wl2: list[dict] = []
    try:
        print("ingesting real media into a scratch database (workload 2 only)...")
        ingest_real_images(engine)
        ingest_real_audio(engine)
        for scale_label, target in zip(SCALE_LABELS, SCALE_TARGETS):
            print(f"=== scale checkpoint: {scale_label} ===")
            if target is not None:
                ingest_synthetic_images(engine, target)
            all_wl2 += workload_structured_query(engine, scale_label)
            write_csv(os.path.join(RESULTS_DIR, "workload2_structured_query.csv"), all_wl2)
            print(f"  checkpoint {scale_label} done.")
    finally:
        engine.close()
        shutil.rmtree(scratch_catalog, ignore_errors=True)
        shutil.rmtree(scratch_index, ignore_errors=True)

    wl1 = read_csv_numeric(os.path.join(RESULTS_DIR, "workload1_point_lookup.csv"))
    wl3 = read_csv_numeric(os.path.join(RESULTS_DIR, "workload3_exact_similarity.csv"))
    wl4 = read_csv_numeric(os.path.join(RESULTS_DIR, "workload4_ann_vs_exact.csv"))
    wl5 = read_csv_numeric(os.path.join(RESULTS_DIR, "workload5_hybrid.csv"))
    stats = read_csv_numeric(os.path.join(RESULTS_DIR, "dataset_stats.csv"))
    make_plots(wl1, all_wl2, wl4, wl5)
    write_summary(stats, wl1, all_wl2, wl3, wl4, wl5)
    print("workload 2 rerun complete; results/workload2_structured_query.csv, "
          "results/summary.md, and the plots were regenerated. Other workloads' CSVs untouched.")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "environment.json"), "w") as f:
        json.dump(collect_environment(), f, indent=2)

    if not os.path.isdir(HOLDOUT_IMAGE_DIR) or len(os.listdir(HOLDOUT_IMAGE_DIR)) < N_QUERIES:
        download_main()

    engine = Engine()
    rng = np.random.default_rng(999)

    all_dataset_stats = []
    all_wl1, all_wl2, all_wl3, all_wl4, all_wl5 = [], [], [], [], []

    try:
        print("ingesting real media (images + audio)...")
        ingest_real_images(engine)
        ingest_real_audio(engine)

        for scale_label, target in zip(SCALE_LABELS, SCALE_TARGETS):
            print(f"=== scale checkpoint: {scale_label} ===")
            if target is not None:
                ingest_synthetic_images(engine, target)

            print("  building ANN indexes...")
            ann_build_times = engine.build_ann_indexes()

            print("  collecting dataset stats...")
            all_dataset_stats.append(collect_dataset_stats(engine, scale_label, ann_build_times))

            live_ids = [engine.catalog.object_id_for_vector_row(MEDIA_TYPE_IMAGE, r)
                        for r in engine.catalog.live_vector_rows(MEDIA_TYPE_IMAGE)]
            rng.shuffle(live_ids)

            print("  workload 1: point lookup...")
            all_wl1 += workload_point_lookup(engine, scale_label, live_ids)
            print("  workload 2: structured metadata query...")
            all_wl2 += workload_structured_query(engine, scale_label)

            print("  embedding held-out query images once for workloads 3/4/5...")
            files = holdout_files(HOLDOUT_IMAGE_DIR, N_QUERIES)
            cache = embed_once(files, "image", engine)

            print("  workload 3: exact similarity search...")
            all_wl3 += workload_exact_similarity(engine, scale_label, files, cache)
            print("  workload 4: ANN vs exact...")
            all_wl4 += workload_ann_vs_exact(engine, scale_label, files, cache)
            print("  workload 5: hybrid query...")
            all_wl5 += workload_hybrid(engine, scale_label, files, cache)

            write_csv(os.path.join(RESULTS_DIR, "dataset_stats.csv"), all_dataset_stats)
            write_csv(os.path.join(RESULTS_DIR, "workload1_point_lookup.csv"), all_wl1)
            write_csv(os.path.join(RESULTS_DIR, "workload2_structured_query.csv"), all_wl2)
            write_csv(os.path.join(RESULTS_DIR, "workload3_exact_similarity.csv"), all_wl3)
            write_csv(os.path.join(RESULTS_DIR, "workload4_ann_vs_exact.csv"), all_wl4)
            write_csv(os.path.join(RESULTS_DIR, "workload5_hybrid.csv"), all_wl5)
            print(f"  checkpoint {scale_label} done, results written so far.")
    finally:
        engine.close()

    make_plots(all_wl1, all_wl2, all_wl4, all_wl5)
    write_summary(all_dataset_stats, all_wl1, all_wl2, all_wl3, all_wl4, all_wl5)
    print("benchmark complete.")


def make_plots(wl1, wl2, wl4, wl5) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in ["index", "scan"]:
        rows = [r for r in wl1 if r["method"] == method]
        ax.plot([r["scale_label"] for r in rows], [r["p50_ms"] for r in rows], marker="o", label=method)
    ax.set_title("Workload 1: point lookup, p50 latency")
    ax.set_xlabel("scale")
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
    ax.set_xlabel("scale")
    ax.set_ylabel("recall@10")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "workload4_recall.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    scales_present = sorted({r["scale_label"] for r in wl5}, key=lambda s: SCALE_LABELS.index(s))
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
    ax.set_title("Workload 5: hybrid strategy p50 latency vs. camera selectivity\n(solid = filter-first, dashed = vector-first, one color per scale)")
    ax.set_xlabel("selectivity (fraction of images matching camera)")
    ax.set_ylabel("p50 latency (ms, log scale)")
    ax.legend(fontsize=7, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "workload5_hybrid.png"))
    plt.close(fig)

    at_100k = sorted([r for r in wl2 if r["scale_label"] == "100k"], key=lambda r: r["selectivity"])
    if at_100k:
        fig, ax = plt.subplots(figsize=(7, 5))
        for method, marker, color in [("index", "o", "tab:blue"), ("scan", "s", "tab:orange")]:
            rows = [r for r in at_100k if r["method"] == method]
            ax.plot([r["selectivity"] for r in rows], [r["p50_page_requests_cold"] for r in rows],
                     marker=marker, color=color, label=method)
            if method == "index":  # scan is a flat reference line; labeling it too just overlaps
                for r in rows:
                    ax.annotate(r["camera"], (r["selectivity"], r["p50_page_requests_cold"]),
                                fontsize=7, textcoords="offset points", xytext=(4, 6))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("Workload 2 @ 100k: index vs. scan cold page requests\nvs. camera selectivity")
        ax.set_xlabel("selectivity (fraction of images matching camera)")
        ax.set_ylabel("p50 cold page requests (log scale)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "workload2_page_requests_vs_selectivity.png"))
        plt.close(fig)


def write_summary(dataset_stats, wl1, wl2, wl3, wl4, wl5) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lines = ["# Results Summary", ""]
    lines.append("Generated entirely by `scripts/benchmark.py`; see `results/*.csv` for raw numbers "
                  "and `results/environment.json` for hardware/software versions.")
    lines.append("")
    lines.append("## Dataset at each scale checkpoint")
    lines.append("")
    lines.append("| scale | total objects | images | audio | synthetic images | embeddings | storage (MB) |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in dataset_stats:
        storage_mb = (s["catalog_storage_bytes"] + s["media_storage_bytes"] + s["index_storage_bytes"]) / 1e6
        lines.append(
            f"| {s['scale_label']} | {s['total_objects']} | {s['image_count']} | {s['audio_count']} | "
            f"{s['synthetic_image_count']} | {s['embedding_count']} | {storage_mb:.1f} |"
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
        lines.append(f"| {r['scale_label']} | {r['strategy']} (camera={r['camera']}) | {r['p50_ms']:.3f} | "
                      f"{r['p95_ms']:.3f} | {r['recall_at_10']:.3f} | "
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
    lines.append("## Workload 2: indexed vs. full scan, per camera (structured query)")
    lines.append("")
    lines.append(f"Same {N_QUERIES_PER_CAMERA} fixed timestamp thresholds reused for every camera and "
                  "at every scale -- only camera (selectivity) and corpus size vary.")
    lines.append("")
    lines.append("| scale | camera | selectivity | method | p50 (ms) | p95 (ms) | p50 cold page requests |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in sorted(wl2, key=lambda r: (SCALE_LABELS.index(r["scale_label"]), r["selectivity"], r["method"])):
        lines.append(f"| {r['scale_label']} | {r['camera']} | {r['selectivity']:.4f} | {r['method']} | "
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
    or by per-row metadata materialization (see DECISIONS.md, "Why the
    crossover happens where it does"). Pure post-processing of
    workload3/workload5/dataset_stats -- no rerun, no database access."""
    image_count_by_scale = {s["scale_label"]: s["image_count"] for s in stats}
    rows = []
    for r in wl3:
        us_per_row = r["p50_ms"] * 1000 / r["p50_candidates_examined"]
        rows.append({
            "scale_label": r["scale_label"], "method": "exact_scan", "camera": "",
            "surviving_rows": r["p50_candidates_examined"], "us_per_row": us_per_row,
        })
    for r in wl5:
        if r["strategy"] != "filter_first":
            continue
        surviving = r["selectivity"] * image_count_by_scale[r["scale_label"]]
        if surviving < 20:  # tiny-N: fixed per-query overhead dominates, not a per-row rate
            continue
        us_per_row = r["p50_ms"] * 1000 / surviving
        rows.append({
            "scale_label": r["scale_label"], "method": "filter_first", "camera": r["camera"],
            "surviving_rows": surviving, "us_per_row": us_per_row,
        })
    return rows


def observations(wl1, wl2, wl5) -> list[str]:
    """Numbers here are pulled straight from wl1/wl2/wl5 (already measured
    by the workload functions above) -- this just calls out two findings
    that are easy to miss by eyeballing the full tables."""
    lines = ["", "## Observations"]

    # 1) The filter-first/vector-first crossover camera, per scale.
    lines.append("")
    lines.append("**The hybrid crossover point moves as the corpus grows.** For each scale, the "
                  "lowest-selectivity camera where vector-first's p50 beats filter-first's p50:")
    for scale in sorted({r["scale_label"] for r in wl5}, key=lambda s: SCALE_LABELS.index(s)):
        by_camera = sorted(
            [r["camera"] for r in wl5 if r["scale_label"] == scale and r["strategy"] == "filter_first"],
            key=lambda cam: next(r["selectivity"] for r in wl5 if r["scale_label"] == scale
                                  and r["strategy"] == "filter_first" and r["camera"] == cam),
        )
        crossover_camera = None
        for cam in by_camera:
            ff = next(r for r in wl5 if r["scale_label"] == scale and r["strategy"] == "filter_first" and r["camera"] == cam)
            vf = next(r for r in wl5 if r["scale_label"] == scale and r["strategy"] == "vector_first" and r["camera"] == cam)
            if vf["p50_ms"] < ff["p50_ms"]:
                crossover_camera = (cam, ff["selectivity"], ff["p50_ms"], vf["p50_ms"])
                break
        if crossover_camera:
            cam, sel, ff_ms, vf_ms = crossover_camera
            lines.append(f"- {scale}: `{cam}` (selectivity={sel:.4f}) -- filter_first {ff_ms:.2f}ms, "
                          f"vector_first {vf_ms:.2f}ms")

    # 2) Index vs. scan cold page requests, workload 2, broken out per
    # camera (selectivity) at every scale, using the same fixed timestamp
    # thresholds for every camera and every scale (no RNG/camera-mix
    # confound left -- see DECISIONS.md).
    lines.append("")
    lines.append(
        "**The composite index reads fewer cold pages than a full scan only below a certain "
        "selectivity.** p50 cold page requests, index vs. scan, per camera, workload 2 (structured "
        "query), every scale (same fixed timestamp thresholds reused for every camera/scale):"
    )
    for scale in sorted({r["scale_label"] for r in wl2}, key=lambda s: SCALE_LABELS.index(s)):
        at_scale = [r for r in wl2 if r["scale_label"] == scale]
        for cam in sorted(CAMERAS, key=lambda c: next(
                r["selectivity"] for r in at_scale if r["camera"] == c and r["method"] == "index")):
            idx = next(r for r in at_scale if r["camera"] == cam and r["method"] == "index")
            scan = next(r for r in at_scale if r["camera"] == cam and r["method"] == "scan")
            idx_pages, scan_pages = idx["p50_page_requests_cold"], scan["p50_page_requests_cold"]
            marker = "index wins" if idx_pages < scan_pages else "scan wins"
            lines.append(f"- {scale}, `{cam}` (selectivity={idx['selectivity']:.4f}): index "
                          f"{idx_pages:.0f} pages, scan {scan_pages:.0f} pages -- {marker}")

    lines.append("")
    lines.append(
        "**Selectivity below which the index reads fewer pages than the scan:** bracketed between the "
        "highest-selectivity camera where the index still wins and the lowest-selectivity camera where "
        "it doesn't, at each scale:"
    )
    for scale in sorted({r["scale_label"] for r in wl2}, key=lambda s: SCALE_LABELS.index(s)):
        at_scale = [r for r in wl2 if r["scale_label"] == scale]
        ordered_cams = sorted(CAMERAS, key=lambda c: next(
            r["selectivity"] for r in at_scale if r["camera"] == c and r["method"] == "index"))
        last_index_wins, first_scan_wins = None, None
        for cam in ordered_cams:
            idx = next(r for r in at_scale if r["camera"] == cam and r["method"] == "index")
            scan = next(r for r in at_scale if r["camera"] == cam and r["method"] == "scan")
            if idx["p50_page_requests_cold"] < scan["p50_page_requests_cold"]:
                last_index_wins = (cam, idx["selectivity"])
            elif first_scan_wins is None:
                first_scan_wins = (cam, idx["selectivity"])
        if last_index_wins and first_scan_wins:
            lines.append(f"- {scale}: index wins through `{last_index_wins[0]}` "
                         f"(selectivity={last_index_wins[1]:.4f}), scan wins from `{first_scan_wins[0]}` "
                         f"(selectivity={first_scan_wins[1]:.4f}) -- crossover bracketed in "
                         f"({last_index_wins[1]:.4f}, {first_scan_wins[1]:.4f}]")
        elif last_index_wins:
            lines.append(f"- {scale}: index wins at every camera tested (up to selectivity="
                         f"{last_index_wins[1]:.4f})")
        else:
            lines.append(f"- {scale}: scan wins at every camera tested (selectivity >= "
                         f"{first_scan_wins[1]:.4f})")
    lines.append(
        "See `results/workload2_page_requests_vs_selectivity.png` for the 100k picture: scan's page "
        "cost is flat (it always reads the whole heap regardless of camera), while the index's rises "
        "with selectivity and crosses the scan's line within the bracket above. LIMIT is never pushed "
        "into either plan (`mmdb/query/executor.py:_metadata_candidates` always fetches and "
        "JSON-deserializes every predicate-matching row before `_rows_from_records` truncates to LIMIT "
        "at the end), so cost tracks predicate selectivity x corpus size, not the requested result "
        "count. The composite index is also not clustered with the heap, so RIDs returned in (camera, "
        "timestamp) order touch heap pages in close to random order -- above the bracketed selectivity, "
        "that cost exceeds a plain sequential scan's. Latency is still lower with the index at every "
        "camera and scale tested (`results/workload2_structured_query.csv`'s p50_ms column -- fewer "
        "rows are JSON-deserialized on average, even when more *pages* are touched), so this is a "
        "page-I/O finding, not a wall-clock one."
    )

    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload2-only", action="store_true",
                         help="rerun only workload 2 (structured query), at all four scale "
                              "checkpoints in a scratch database, leaving every other workload's "
                              "results untouched")
    parser.add_argument("--per-row-cost-only", action="store_true",
                         help="recompute results/per_row_cost.csv from the existing "
                              "workload3/workload5/dataset_stats CSVs -- no database access, no rerun")
    args = parser.parse_args()
    if args.workload2_only:
        run_workload2_only()
    elif args.per_row_cost_only:
        wl3 = read_csv_numeric(os.path.join(RESULTS_DIR, "workload3_exact_similarity.csv"))
        wl5 = read_csv_numeric(os.path.join(RESULTS_DIR, "workload5_hybrid.csv"))
        stats = read_csv_numeric(os.path.join(RESULTS_DIR, "dataset_stats.csv"))
        rows = compute_per_row_cost(wl3, wl5, stats)
        write_csv(os.path.join(RESULTS_DIR, "per_row_cost.csv"), rows)
        print(f"wrote results/per_row_cost.csv ({len(rows)} rows)")
    else:
        main()
