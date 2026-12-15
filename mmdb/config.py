"""Project-wide constants. Centralized so page layout stays consistent
across the heap file, the B+ trees, and the buffer pool."""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MEDIA_DIR = os.path.join(DATA_DIR, "media")
CATALOG_DIR = os.path.join(DATA_DIR, "catalog")
INDEX_DIR = os.path.join(DATA_DIR, "indexes")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

PAGE_SIZE = 4096

# Buffer pool default capacity, in pages. ~800 pages * 4KB = ~3.2MB resident,
# small enough that cold-vs-warm behavior is observable in the benchmark
# without manually pinning pages.
DEFAULT_BUFFER_POOL_CAPACITY = 800

MEDIA_TYPE_IMAGE = 0
MEDIA_TYPE_AUDIO = 1
MEDIA_TYPE_NAMES = {MEDIA_TYPE_IMAGE: "image", MEDIA_TYPE_AUDIO: "audio"}
MEDIA_TYPE_CODES = {v: k for k, v in MEDIA_TYPE_NAMES.items()}

IMAGE_EMBEDDING_DIM = 512  # clip-ViT-B-32
AUDIO_EMBEDDING_DIM = 80  # 40 MFCCs: mean + std

CAMERA_FIELD_WIDTH = 16  # bytes, fixed-width ascii field for the composite index

# Selectivity below which the hybrid planner picks filter-first over
# vector-first (ANN). Measured in results/workload5_hybrid.csv: at every
# scale checkpoint (25k/50k/100k objects) filter-first wins at ~1%
# selectivity (camera='dashcam') and vector-first wins at ~10%
# (camera='drone'); 0.05 sits between those two measured points. See
# DECISIONS.md ("Filter-first vs. vector-first hybrid execution").
HYBRID_SELECTIVITY_THRESHOLD = 0.05
