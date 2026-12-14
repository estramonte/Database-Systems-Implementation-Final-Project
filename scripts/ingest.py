#!/usr/bin/env python3
"""Ingest the real media (images + audio), then grow the catalog with
synthetic image records up to a target total object count.

Camera values are assigned from a fixed, controlled distribution (per
PROMPT.md: drone=10%, plus ~0.1%/1%/39%/50% for the others) so that
hybrid-query selectivity stays meaningful at every scale checkpoint. All
of camera, speaker, and timestamp are fabricated (no such ground truth
exists in CIFAR-10 or ESC-50); tag, width/height, duration, and
sample_rate are real, derived from the dataset / media file.

Safe to re-run: ingesting real media skips files already in the catalog;
growing synthetic data only adds the difference up to --target.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.config import CATALOG_DIR, DATA_DIR, MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE, PROJECT_ROOT
from mmdb.engine import Engine
from scripts.download_data import AUDIO_DIR, IMAGE_DIR, main as download_main

SEED = 513

CAMERAS = ["spycam", "dashcam", "drone", "tablet", "phone"]
CAMERA_WEIGHTS = np.array([0.001, 0.01, 0.10, 0.39, 0.499])
CAMERA_WEIGHTS = CAMERA_WEIGHTS / CAMERA_WEIGHTS.sum()

N_SPEAKERS = 30
SPEAKER_UNKNOWN_PROB = 0.10

TIMESTAMP_START = 1_700_000_000   # 2023-11-14
TIMESTAMP_END = 1_798_761_600     # 2026-12-31


def _rng_for(seed_offset: int) -> np.random.Generator:
    return np.random.default_rng(SEED + seed_offset)


def _already_ingested_locations(engine: Engine) -> set[str]:
    return {rec.physical_location for rec in engine.catalog.scan_live() if not rec.is_synthetic}


def ingest_real_images(engine: Engine) -> int:
    rng = _rng_for(1)
    done = _already_ingested_locations(engine)
    count = 0
    for fname in sorted(os.listdir(IMAGE_DIR)):
        rel = os.path.join("image", fname)
        if rel in done:
            continue
        abs_path = os.path.join(IMAGE_DIR, fname)
        tag = fname.rsplit(".", 1)[0].split("_", 1)[1]
        camera = str(rng.choice(CAMERAS, p=CAMERA_WEIGHTS))
        timestamp = int(rng.integers(TIMESTAMP_START, TIMESTAMP_END))
        engine.catalog.ingest_image(
            abs_path, rel, {"camera": camera, "tag": tag, "width": 32, "height": 32}, timestamp,
        )
        count += 1
        if count % 500 == 0:
            print(f"  ingested {count} real images...")
    return count


def _esc50_categories() -> dict[str, str]:
    meta_path = os.path.join(DATA_DIR, "raw", "ESC-50-master", "meta", "esc50.csv")
    return {row["filename"]: row["category"] for row in csv.DictReader(open(meta_path))}


def ingest_real_audio(engine: Engine) -> int:
    rng = _rng_for(2)
    done = _already_ingested_locations(engine)
    categories = _esc50_categories()
    speaker_pool = [f"speaker_{i:03d}" for i in range(N_SPEAKERS)]
    count = 0
    for fname in sorted(os.listdir(AUDIO_DIR)):
        rel = os.path.join("audio", fname)
        if rel in done:
            continue
        abs_path = os.path.join(AUDIO_DIR, fname)
        tag = categories.get(fname, "unknown")
        is_unknown_speaker = rng.random() < SPEAKER_UNKNOWN_PROB
        speaker = "unknown" if is_unknown_speaker else str(rng.choice(speaker_pool))
        info = sf.info(abs_path)
        timestamp = int(rng.integers(TIMESTAMP_START, TIMESTAMP_END))
        engine.catalog.ingest_audio(
            abs_path, rel,
            {"speaker": speaker, "tag": tag, "duration": round(info.frames / info.samplerate, 2),
             "sample_rate": info.samplerate},
            timestamp,
        )
        count += 1
        if count % 500 == 0:
            print(f"  ingested {count} real audio clips...")
    return count


def calibrate_noise_sigma(parent_vectors: np.ndarray, target: float = 0.85, tol: float = 0.005,
                           trials: int = 200, seed: int = SEED) -> tuple[float, float]:
    """Binary search for the Gaussian noise std that makes a noised,
    renormalized copy have ~`target` cosine similarity to its parent, on
    average over `trials` samples. Returns (sigma, measured_mean_cosine)."""
    rng = np.random.default_rng(seed + 99)
    dim = parent_vectors.shape[1]

    def mean_cosine(sigma: float) -> float:
        idx = rng.integers(0, len(parent_vectors), size=trials)
        parents = parent_vectors[idx]
        noise = rng.normal(scale=sigma, size=(trials, dim)).astype(np.float32)
        noised = parents + noise
        noised /= np.linalg.norm(noised, axis=1, keepdims=True)
        return float(np.mean(np.sum(parents * noised, axis=1)))

    lo, hi = 1e-4, 2.0
    for _ in range(40):
        mid = (lo + hi) / 2
        c = mean_cosine(mid)
        if abs(c - target) <= tol:
            return mid, c
        if c > target:  # too similar -> need more noise
            lo = mid
        else:
            hi = mid
    return mid, c


def ingest_synthetic_images(engine: Engine, target_total: int) -> int:
    current_total = engine.catalog.count()
    needed = target_total - current_total
    if needed <= 0:
        print(f"already at {current_total} >= target {target_total}, nothing to add")
        return 0

    real_image_records = [
        rec for rec in engine.catalog.scan_live()
        if rec.media_type == MEDIA_TYPE_IMAGE and not rec.is_synthetic
    ]
    if not real_image_records:
        raise RuntimeError("no real images ingested yet; run real ingestion first")

    matrix = engine.catalog.vector_matrix(MEDIA_TYPE_IMAGE)
    parent_vectors = matrix[[r.vector_slot for r in real_image_records]]
    sigma, measured_cosine = calibrate_noise_sigma(parent_vectors)
    print(f"  calibrated synthetic noise sigma={sigma:.4f} (measured mean cosine={measured_cosine:.4f})")
    os.makedirs(CATALOG_DIR, exist_ok=True)
    with open(os.path.join(CATALOG_DIR, "synthetic_calibration.json"), "w") as f:
        json.dump({"sigma": sigma, "measured_mean_cosine": measured_cosine, "target": 0.85}, f, indent=2)

    rng = _rng_for(3)
    dim = parent_vectors.shape[1]
    n_parents = len(real_image_records)
    added = 0
    t0 = time.perf_counter()
    while added < needed:
        parent = real_image_records[int(rng.integers(0, n_parents))]
        parent_vec = matrix[parent.vector_slot]
        noise = rng.normal(scale=sigma, size=dim).astype(np.float32)
        synthetic_vec = parent_vec + noise
        synthetic_vec = synthetic_vec / np.linalg.norm(synthetic_vec)

        camera = str(rng.choice(CAMERAS, p=CAMERA_WEIGHTS))
        timestamp = int(rng.integers(TIMESTAMP_START, TIMESTAMP_END))
        metadata = dict(parent.metadata)
        metadata["camera"] = camera
        engine.catalog.ingest_precomputed(
            MEDIA_TYPE_IMAGE, parent.physical_location, parent.size, synthetic_vec, metadata,
            timestamp, is_synthetic=True,
        )
        added += 1
        if added % 5000 == 0:
            print(f"  added {added}/{needed} synthetic images...")
    elapsed = time.perf_counter() - t0
    print(f"  added {added} synthetic images in {elapsed:.1f}s")
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=None,
                         help="total object count to reach via synthetic images (default: real data only)")
    parser.add_argument("--skip-ann-build", action="store_true")
    args = parser.parse_args()

    if not os.path.isdir(IMAGE_DIR) or not os.path.isdir(AUDIO_DIR):
        print("raw data not found, downloading...")
        download_main()

    engine = Engine()
    try:
        print("ingesting real images...")
        n_img = ingest_real_images(engine)
        print(f"  {n_img} new real images ingested")
        print("ingesting real audio...")
        n_aud = ingest_real_audio(engine)
        print(f"  {n_aud} new real audio clips ingested")
        print(f"total objects after real ingestion: {engine.catalog.count()}")

        if args.target is not None:
            print(f"growing synthetic images to reach {args.target} total objects...")
            ingest_synthetic_images(engine, args.target)

        if not args.skip_ann_build:
            print("building ANN indexes...")
            timings = engine.build_ann_indexes()
            for label, seconds in timings.items():
                print(f"  {label}: {seconds:.2f}s")

        print(f"final total objects: {engine.catalog.count()}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
