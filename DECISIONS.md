# Design Decisions

This file tracks every decision called for in section 13 of the project
spec: the choice made, the alternative considered, the tradeoff, and (once
Stage 5 produces numbers) a pointer to the measured evidence in `results/`.

## Media storage strategy

**Choice:** media payloads (images, audio clips) live as individual files
under `data/media/<type>/...`; the catalog stores only `physical_location`
(a relative path) and `size`. Metadata and embeddings live in our own
on-disk structures (heap file + vector files), not inside the media
payload.

**Alternative considered:** store small payloads inline in the catalog
(the PDF's "database storage" option), keeping only large files external.

**Tradeoff:** inlining avoids a second file-open per object retrieved, but
CIFAR images (~1-3KB) and 5s audio clips (~100-200KB) are heterogeneous
enough in size that inlining the larger ones would blow up heap page
occupancy and complicate the slotted-page free-space math (a payload
bigger than one page needs spanning records, which we'd rather not build).
Keeping payloads as plain files is simpler, matches how real systems treat
large objects (BLOB-as-file-reference), and keeps the catalog's record
format small and fixed-width where it matters (the `deleted` flag's
in-place patch requires a stable header layout).

## Metadata representation

**Choice:** the catalog is our own heap file of 4KB slotted pages (see
`mmdb/storage/page.py`, `mmdb/storage/heap_file.py`). Each record has a
fixed 35-byte header (object_id, media_type, deleted, is_synthetic, size,
timestamp, vector_slot) followed by two variable-length fields
(physical_location, a JSON blob of modality-specific metadata).

**Alternative considered:** one slotted record per object with *all*
fields (including metadata) at fixed offsets, by pre-declaring every
possible metadata column.

**Tradeoff:** a fully fixed-width record is cheaper to patch and scan, but
images and audio have different metadata schemas (camera/width/height vs.
speaker/duration/sample_rate), and the spec allows "at least three
additional structured attributes" without fixing what they are. JSON in a
length-prefixed trailer keeps the schema open at the cost of having to
deserialize JSON for every scanned record and every value that feeds the
planner's selectivity counts. We kept the *header* fixed-width specifically
so the `deleted` flag can be flipped with a single-byte in-place patch
(`HeapFile.patch_bytes`) instead of rewriting the whole slot.

## Caching strategy

**Choice:** a single LRU buffer pool (`mmdb/storage/buffer_pool.py`) shared
by the catalog heap file and both B+ trees, keyed by `(file_key, page_id)`.
Write-back only (dirty pages are written when evicted or on explicit
flush), capacity in pages, not bytes. The pool is also the system's single
point of instrumentation: every page access anywhere in the system
increments `logical_requests`, and misses increment `physical_reads`
(`hits = logical_requests - physical_reads`). `clear()` empties the cache
(writing back dirty pages first) to simulate a cold start for the Stage 5
page-count measurements, while latency is measured warm.

**Alternative considered:** per-file buffer pools (one for the catalog, one
per B+ tree), or no pooling at all (read/write every page straight through
to disk).

**Tradeoff:** per-file pools would avoid one access method starving
another of frames, but a single shared pool is what makes "page requests"
a single, comparable number across physical plans (full scan vs. indexed
lookup vs. hybrid) -- which is exactly what Stage 5 needs to compare. The
cost is that a large catalog scan can evict B+ tree pages (and vice
versa); we accept that because our object counts (≤100k) keep the working
set small relative to the pool's default 800-page (~3.2MB) capacity.

## Whole-object vs. windowed audio indexing

**Choice:** audio is indexed at whole-clip granularity -- one embedding
per 5-second ESC-50 clip, no sub-clip windowing. (Video is out of scope;
see `mmdb/query` and the README for the "not supported" error.)

**Alternative considered:** fixed-length audio windows (e.g. 1s segments
with a global + N segment embeddings per clip, mirroring the PDF's video
segmentation example).

**Tradeoff:** windowing gives finer-grained retrieval (a query can match a
sub-event inside a clip) and lets "result interpretation" point to *where*
in the clip the match is, at the cost of N times the embeddings, N times
the index size, and a two-level result model (segment -> parent object)
that every query path (exact scan, ANN, hybrid) would have to know about.
Since ESC-50 clips are already short, single-event recordings (5s, one
labeled category each), windowing would mostly re-discover the same label
at finer resolution without adding retrieval value for this dataset, so we
took the simpler whole-object path and documented the tradeoff rather than
building infrastructure the dataset can't exercise.

## Embedding inference device

**Choice:** `sentence-transformers` loads `clip-ViT-B-32` with `device="cpu"`
explicitly, instead of letting it auto-select Apple's MPS (Metal) GPU
backend.

**Alternative considered:** the library default, which on Apple Silicon
auto-selects `mps`.

**Tradeoff:** CPU inference is slower, but on this machine's torch build
the first linear layer run on MPS throws an uncaught Objective-C exception
(`-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`) and
aborts the process -- a torch/macOS compatibility bug, not something our
code can catch (it crashes below the Python exception layer). Correctness
beats GPU speed for a one-time embedding pass over ≤5000 images.

## Use of external libraries

**Choice:** `sentence-transformers` (`clip-ViT-B-32`) for image embeddings,
`librosa` (40 MFCCs, mean+std -> 80-dim) for audio embeddings, `hnswlib`
for the ANN index, `numpy` for exact vector search and page math,
`psutil` for process memory measurement, `matplotlib` for result plots.
Everything that counts as "the database" per the spec -- storage, buffer
pool, heap file, both B+ trees, the query language, the planner, and the
exhaustive vector scan -- is hand-written.

**Alternative considered:** hand-rolled embeddings (e.g. a small
from-scratch CNN) or a different ANN library (e.g. IVF via faiss).

**Tradeoff:** the assignment explicitly permits (and for the traditional
index, explicitly *requires implementing ourselves*) using existing
libraries for media decoding/embedding and ANN. Faiss is heavier to install
on Apple Silicon and its IVF index needs a training step that complicates
the "ingest real data, then grow synthetically" scaling story; hnswlib's
incremental `add_items` fits an append-only ingestion workflow directly.

---

*(Indexed attributes, traditional index structure, page/node layout,
vector similarity metric, ANN parameters, filter-first vs. vector-first,
and update/deletion handling are added as Stages 2-4 land.)*
