#!/usr/bin/env python3
"""Build a catalog from the real fetched data (scripts/download_data.py).
Every object is real; there is no synthetic scaling.

    python scripts/ingest.py --scale 5k        # also: 10k, 25k, all

Each scale is built into data/scales/<scale>/{catalog,indexes}. The image
set for a scale is a prefix of one fixed-seed ordering of the fetched pool,
so 5k is a subset of 10k is a subset of 25k. Every scale gets the same
audio: all downloaded Xeno-canto clips <= 60 s, minus the held-out ones.

Resumable: embeddings (the slow part, CLIP on CPU) are cached in
data/embeddings/ in chunks and shared across scales, so 25k reuses 10k's
vectors. A scale directory is marked COMPLETE only at the very end; an
interrupted build is wiped and redone from the cache on the next run.
"""

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.config import DATA_DIR, MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE, PROJECT_ROOT, SCALES, SCALES_DIR
from mmdb.engine import Engine
from scripts import adapters as ad
from scripts.download_data import INAT_DOWNLOADS, INAT_SELECTION, XC_DOWNLOADS, XC_SELECTION, read_json

EMBED_DIR = os.path.join(DATA_DIR, "embeddings")
IMAGE_BATCH = 64
CHUNK = 512


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class EmbeddingCache:
    """source id -> vector, persisted as append-only .npz chunks."""

    def __init__(self, kind: str):
        self.dir = os.path.join(EMBED_DIR, kind)
        os.makedirs(self.dir, exist_ok=True)
        self.vectors: dict[str, np.ndarray] = {}
        for name in sorted(os.listdir(self.dir)):
            if name.endswith(".npz"):
                with np.load(os.path.join(self.dir, name)) as z:
                    for i, v in zip(z["ids"], z["vecs"]):
                        self.vectors[str(i)] = v

    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        n = len([f for f in os.listdir(self.dir) if f.endswith(".npz")])
        path = os.path.join(self.dir, f"chunk_{n:05d}.npz")
        tmp = path + ".tmp.npz"
        np.savez(tmp, ids=np.array(ids), vecs=vecs.astype(np.float32))
        os.replace(tmp, path)
        for i, v in zip(ids, vecs):
            self.vectors[i] = v


def _progress(done: int, total: int, t0: float, what: str) -> None:
    rate = done / max(time.time() - t0, 1e-6)
    log(f"  embedded {done}/{total} {what} ({rate:.1f}/s, ETA {(total - done) / rate / 60:.1f} min)")


def embed_images(cache: EmbeddingCache, items: list[tuple[str, str]]) -> None:
    todo = [(i, p) for i, p in items if i not in cache.vectors]
    if not todo:
        return
    from mmdb.embeddings.image_embedder import ImageEmbedder
    emb = ImageEmbedder()
    log(f"embedding {len(todo)} images with CLIP on CPU ({len(items) - len(todo)} cached)...")
    t0, pend_ids, pend_vecs = time.time(), [], []
    for start in range(0, len(todo), IMAGE_BATCH):
        batch = todo[start:start + IMAGE_BATCH]
        pend_vecs.append(emb.embed_many([p for _, p in batch], batch_size=IMAGE_BATCH))
        pend_ids += [i for i, _ in batch]
        if len(pend_ids) >= CHUNK or start + IMAGE_BATCH >= len(todo):
            cache.add(pend_ids, np.concatenate(pend_vecs))
            pend_ids, pend_vecs = [], []
            _progress(min(start + IMAGE_BATCH, len(todo)), len(todo), t0, "images")


def embed_audio(cache: EmbeddingCache, items: list[tuple[str, str]]) -> None:
    todo = [(i, p) for i, p in items if i not in cache.vectors]
    if not todo:
        return
    from mmdb.embeddings.audio_embedder import AudioEmbedder
    emb = AudioEmbedder()
    log(f"embedding {len(todo)} audio clips (MFCC) ({len(items) - len(todo)} cached)...")
    t0, pend_ids, pend_vecs = time.time(), [], []
    for n, (i, p) in enumerate(todo, 1):
        pend_ids.append(i)
        pend_vecs.append(emb.embed(p))
        if len(pend_ids) >= 200 or n == len(todo):
            cache.add(pend_ids, np.stack(pend_vecs))
            pend_ids, pend_vecs = [], []
            _progress(n, len(todo), t0, "clips")


def load_sources():
    isel, iman = read_json(INAT_SELECTION), read_json(INAT_DOWNLOADS)
    xsel, xman = read_json(XC_SELECTION), read_json(XC_DOWNLOADS)
    if not (isel and iman and xsel and xman):
        sys.exit("fetched data not found; run: python scripts/download_data.py")
    return isel, iman, xsel, xman


def build_scale(label: str, rebuild: bool, skip_ann: bool) -> None:
    n_images = SCALES[label]
    scale_dir = os.path.join(SCALES_DIR, label)
    marker = os.path.join(scale_dir, "COMPLETE")
    if os.path.exists(marker) and not rebuild:
        log(f"scale {label} already built at {scale_dir} (use --rebuild to redo)")
        return
    isel, iman, xsel, xman = load_sources()

    image_ids = [str(o) for o in isel["order"][:n_images]]
    missing = [o for o in image_ids if o not in iman["ok"]]
    if len(image_ids) < n_images or missing:
        sys.exit(f"scale {label} needs {n_images} downloaded photos; {len(missing)} of the first "
                 f"{len(image_ids)} are missing -- finish scripts/download_data.py first")
    audio_ids = [x for x in xsel["ingest"] if x in xman["ok"]]

    image_cache, audio_cache = EmbeddingCache("image"), EmbeddingCache("audio")
    embed_images(image_cache, [(o, os.path.join(PROJECT_ROOT, iman["ok"][o]["path"])) for o in image_ids])
    embed_audio(audio_cache, [(x, os.path.join(PROJECT_ROOT, xman["ok"][x]["path"])) for x in audio_ids])

    if os.path.isdir(scale_dir):
        log(f"removing incomplete/old build at {scale_dir}")
        shutil.rmtree(scale_dir)
    engine = Engine(catalog_dir=os.path.join(scale_dir, "catalog"), index_dir=os.path.join(scale_dir, "indexes"))
    t0 = time.time()
    meta_sizes = []
    taxon_counts = {"image": Counter(), "audio": Counter()}
    try:
        log(f"ingesting {len(image_ids)} images into {scale_dir}...")
        for n, o in enumerate(image_ids, 1):
            rec, d = isel["records"][o], iman["ok"][o]
            meta = ad.inat_metadata(rec, d["width"], d["height"])
            meta_sizes.append(len(json.dumps(meta, separators=(",", ":"))))
            taxon_counts["image"][meta["taxon_group"]] += 1
            engine.catalog.ingest_precomputed(
                MEDIA_TYPE_IMAGE, d["path"].replace("data/media/", "", 1), d["bytes"],
                image_cache.vectors[o], meta, rec["timestamp"],
            )
            if n % 2500 == 0:
                log(f"  {n}/{len(image_ids)} images ingested")
        log(f"ingesting {len(audio_ids)} audio clips...")
        for x in audio_ids:
            rec, d = xsel["records"][x], xman["ok"][x]
            meta = ad.xc_metadata(rec, d["duration"])
            meta_sizes.append(len(json.dumps(meta, separators=(",", ":"))))
            taxon_counts["audio"][meta["taxon_group"]] += 1
            engine.catalog.ingest_precomputed(
                MEDIA_TYPE_AUDIO, d["path"].replace("data/media/", "", 1), d["bytes"],
                audio_cache.vectors[x], meta, rec["timestamp"],
            )
        ingest_s = time.time() - t0
        ann_times = {}
        if not skip_ann:
            log("building ANN indexes...")
            ann_times = engine.build_ann_indexes()
        total = engine.catalog.count()
    finally:
        engine.close()

    stats = {
        "scale": label,
        "total_objects": total,
        "image_count": len(image_ids),
        "audio_count": len(audio_ids),
        "synthetic_count": 0,
        "taxon_group_counts": {k: dict(v.most_common()) for k, v in taxon_counts.items()},
        "audio_excluded_over_60s": xsel["excluded_over_60s"],
        "audio_rejected_by_reason": xsel["rejected"],
        "audio_download_failures": len(xman["failed"]),
        "audio_reported_by_api": xsel["num_recordings_reported"],
        "image_download_replacements": len(isel["replacements"]),
        "held_out": {"image": len(isel["holdouts"]), "audio": len(xsel["holdouts"])},
        "metadata_json_bytes": {"mean": round(float(np.mean(meta_sizes)), 1), "max": int(max(meta_sizes))},
        "ingest_seconds": round(ingest_s, 1),
        "ann_build_seconds": ann_times,
    }
    with open(os.path.join(scale_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    with open(marker, "w") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%S\n"))
    log(f"scale {label} complete: {total} objects ({len(image_ids)} images, {len(audio_ids)} audio); "
        f"stats in {scale_dir}/dataset_stats.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scale", required=True, choices=list(SCALES) + ["all"])
    p.add_argument("--rebuild", action="store_true", help="rebuild even if the scale is already complete")
    p.add_argument("--skip-ann-build", action="store_true")
    args = p.parse_args()
    for label in (SCALES if args.scale == "all" else [args.scale]):
        build_scale(label, args.rebuild, args.skip_ann_build)


if __name__ == "__main__":
    main()
