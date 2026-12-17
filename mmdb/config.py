"""Project-wide constants. Centralized so page layout stays consistent
across the heap file, the B+ trees, and the buffer pool."""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MEDIA_DIR = os.path.join(DATA_DIR, "media")
CATALOG_DIR = os.path.join(DATA_DIR, "catalog")
INDEX_DIR = os.path.join(DATA_DIR, "indexes")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
QUERIES_DIR = os.path.join(PROJECT_ROOT, "queries")  # held-out query media, never ingested
SCALES_DIR = os.path.join(DATA_DIR, "scales")  # one catalog + index set per checkpoint

# Image scale checkpoints: nested real subsets of one fetched pool (a
# fixed-seed shuffle; each smaller set is a prefix of the larger ones).
# Audio is the same at every checkpoint.
SCALES = {"5k": 5_000, "10k": 10_000, "25k": 25_000}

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

TAXON_GROUP_FIELD_WIDTH = 16  # bytes, fixed-width ascii field for the composite index

# Selectivity below which the hybrid planner picks filter-first over
# vector-first (ANN). Measured in results/workload5_hybrid.csv (seven
# taxon_group selectivities per scale): at 10k and 25k images filter-first
# wins through Mollusca (~4.9%) and vector-first wins from Insecta
# (~14.4-15.0%), so the crossover is bracketed in (0.0486, 0.1444] at both.
# 0.08 is the geometric midpoint of that shared bracket, rounded -- a point
# inside the bracket, not a measured crossover. At 5k the bracket sits
# higher, (0.1476, 0.3112], and does not overlap; see DECISIONS.md
# ("Filter-first vs. vector-first hybrid execution").
HYBRID_SELECTIVITY_THRESHOLD = 0.08
