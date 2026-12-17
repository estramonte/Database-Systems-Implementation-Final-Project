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
# vector-first (ANN). 0.05 was measured on the previous (CIFAR-10 +
# synthetic metadata) dataset as lying between the selectivities where
# filter-first and vector-first respectively won; see DECISIONS.md
# ("Filter-first vs. vector-first hybrid execution").
# TODO: re-derive this threshold from the iNaturalist taxon_group
# benchmark (workload 5) once it has been run on the new dataset.
HYBRID_SELECTIVITY_THRESHOLD = 0.05
