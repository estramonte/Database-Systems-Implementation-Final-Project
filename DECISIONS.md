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
CIFAR images (~0.6-2.8KB; measured, `data/media/image/*`) and 5s audio
clips (a constant ~431KB -- uncompressed 44.1kHz/16-bit mono WAV; measured,
`data/media/audio/*`) are heterogeneous enough in size that inlining the
larger ones would blow up heap page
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
cost is real, not hypothetical: measured directly at 100k objects, the
catalog heap alone is 2,963 pages (`data/catalog/catalog.heap`, 12.1MB)
and the two B+ trees add another 1,719 (685 + 1,034 pages;
`data/indexes/object_id.btree`, `camera_timestamp.btree`) -- a combined working set of
~4,682 pages, almost 6x the pool's default 800-page (~3.2MB) capacity, not
smaller than it. A full scan or a low-selectivity index lookup evicts the
other access method's pages well before finishing; the Stage 5 benchmark's
`clear()`-before-each-query cold measurement (`scripts/benchmark.py:
run_planned_cold`) is what isolates one plan's own page cost from that
competition, not something the default capacity sidesteps.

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

## Indexed attributes and traditional index structure

**Choice:** a single B+ tree implementation (`mmdb/btree/btree.py`),
instantiated twice: a unique index on `object_id` (8-byte key) and a
composite index on `(camera, timestamp)` (24-byte key: 16-byte
null-padded ASCII camera + 8-byte biased-signed timestamp). Keys are
fixed-width byte strings so the tree never needs a type-aware comparator.
The composite index only contains entries for records that *have* a
`camera` field, i.e. images -- audio's analogous attribute (`speaker`)
isn't part of this index.

**Alternative considered:** a hash index for the unique `object_id`
lookup (the PDF explicitly allows B+ tree, hash, or inverted/tag index),
and/or a single-column index on `camera` with timestamp filtering done
only in the post-filter step.

**Tradeoff:** a hash index would be faster for pure point lookups
(O(1) vs O(log n)) but can't serve the composite index's range scans at
all, and workload 2's example query (`camera = 'drone' AND timestamp >=
...`) wants exactly that range capability. Reusing one B+ tree
implementation for both indexes (rather than building a hash index too)
keeps the amount of from-scratch storage code smaller, at the cost of
object_id lookups being O(log n) instead of O(1) -- in practice a flat,
small constant at this project's scale. Directly inspecting the on-disk
`object_id` tree at 100k objects: 3 node levels (1 root, 3 internal, 680
leaves), leaves averaging 147.1/292 keys (50.4% full, because sequential
`object_id` insertion always splits the rightmost leaf roughly down the
middle rather than packing it full first). That matches the measured
point-lookup cost directly: a `GET` by index costs 4 cold page requests
(header + root + leaf + the heap page) at 7k/25k/50k and 5 at 100k
(`results/workload1_point_lookup.csv`, method=index) -- consistent with
~340 leaves fitting under a single root at 50k (a root can hold up to
341 children), so the extra internal level only appears once the leaf
count passes that threshold, somewhere between 50k and 100k objects
(reasoned from the 100k structure and the measured page counts, not from
a directly-inspected 50k snapshot, since the on-disk tree has since grown
past it). The composite index narrows its range scan using the *tightest*
AND-combined timestamp bound it can extract from the WHERE clause
(`mmdb/query/executor.py:_extract_timestamp_bounds`), then re-checks every
predicate against the fetched rows regardless -- so an imprecise bound
can only cost extra work, never a wrong answer.

## Workload 2 query generation: per-camera breakdown, fixed thresholds

**Choice:** `workload_structured_query` reports index vs. scan separately
for each of the 5 camera values, using the same `N_QUERIES_PER_CAMERA` =
100 fixed timestamp thresholds (`fixed_timestamp_thresholds()`,
`np.random.default_rng(20261215)`) for every camera and at every scale
checkpoint -- 100 queries per camera, 500 per scale, 2,000 total, each
run warm (latency) and cold (page requests), index and scan.

**Alternatives considered (both originally shipped at different points):**
(1) one shared RNG, continuing to advance across checkpoints, drawing a
camera value per query; (2) one fixed-but-mixed 120-query set (same
queries at every scale, but camera values mixed together into one
aggregate index-vs-scan number per scale).

**Tradeoff:** (1) confounded corpus growth with which camera values
happened to get sampled at each checkpoint. (2) removed that cross-scale
confound but replaced it with a within-scale one: aggregating 120 queries
whose camera mix leans arbitrarily toward one selectivity or another
produces a single index-vs-scan number that is driven as much by that
mix as by corpus size (see the "fixed-but-mixed" version's result,
superseded here, in commit history). Breaking the result out per camera
removes both confounds at once, at the cost of 5x more queries (500 vs.
100 per scale) and a correspondingly longer benchmark run.

**Measured result** (`results/workload2_structured_query.csv`,
`results/workload2_page_requests_vs_selectivity.png`): scan's cold page
cost is exactly flat across all 5 cameras at a given scale (211 pages at
7k, 750 at 25k, 1,487 at 50k, 2,963 at 100k -- it always reads the whole
heap regardless of the predicate, confirmed directly: these numbers equal
`data/catalog/catalog.heap`'s page count at each scale). The index's cold
page cost rises steeply with selectivity and crosses scan's flat line
**consistently at every one of the four scale checkpoints**: the index
wins through `dashcam` (selectivity 1.0-1.4%) and loses from `drone`
(selectivity 10.0-11.1%) onward, at 7k, 25k, 50k, *and* 100k alike --
i.e. **the selectivity below which the index reads fewer pages than the
scan is bracketed between ~1% and ~10%**, tightening toward (1.03%,
10.00%] as the corpus grows (the bracket's endpoints converge on this
dataset's true designed camera frequencies -- `dashcam`=1%, `drone`=10%,
see `scripts/ingest.py:CAMERA_WEIGHTS` -- as sample size grows and the
smallest checkpoint's sampling noise shrinks). Latency is still lower
with the index at every camera and scale tested, even where the index
reads more pages -- it still JSON-deserializes far fewer rows on average
than a full scan touches, so the page-count crossover is a page-I/O
finding specifically, not a wall-clock one.

## Page / node organization

**Choice:** one B+ tree node per 4KB page (matching the catalog's page
size), header `(node_type, num_keys, next_leaf)` followed by a flat array
of fixed-width entries -- `[key, RID]` for leaves, `[key, child_ptr]` for
internal nodes (see `mmdb/btree/node.py`). Order (max keys per node) is
*derived* from the page size and key size, not a fixed constant:
`(4096 - 7) // (key_size + value_size)`.

**Alternative considered:** a larger, configurable node size independent
of the storage layer's page size (e.g. 16KB nodes spanning 4 pages).

**Tradeoff:** one-node-per-page keeps every page access -- heap or B+
tree -- going through the exact same buffer pool unit, so "page
requests" is one comparable number across access methods (the thing
Stage 5 needs to measure). A larger node would mean fewer, flatter trees
(higher fanout, shorter trees) at the cost of that uniformity and of
more complex multi-page node I/O.

## Vector similarity metric

**Choice:** cosine similarity throughout (exact and ANN), implemented as
a plain dot product since every stored embedding is L2-normalized at
ingest time.

**Alternative considered:** Euclidean (L2) distance, or raw (non-unit)
inner product.

**Tradeoff:** CLIP and MFCC-derived embeddings are conventionally
compared by cosine similarity (direction, not magnitude, carries the
semantic signal), and normalizing once at ingest turns every similarity
computation into a dot product -- cheaper than computing norms per
query and makes the exact-search baseline (`matrix @ query`) a single
BLAS call.

## ANN structure and parameters

**Choice:** hnswlib, two fixed configurations -- A (M=16,
ef_construction=100, ef_search=32) and B (M=32, ef_construction=200,
ef_search=128) -- per the spec. hnswlib's own integer labels are our
`object_id`s directly (see `mmdb/vectorsearch/ann.py`), so `mark_deleted`
and incremental growth never need a row-index translation table.

**Alternative considered:** IVF/IVFFlat (e.g. via faiss).

**Tradeoff:** HNSW supports incremental `add_items` directly, matching
this project's "ingest real data, then keep adding synthetic data"
workflow; IVF needs an explicit training/clustering step over a
representative sample before any vectors can be added, which doesn't fit
an append-only ingestion story as cleanly. The cost is HNSW's higher
memory overhead per vector (graph links) versus IVF's more compact
inverted lists -- see `results/dataset_stats.csv` for measured index
size vs. object count.

## Filter-first vs. vector-first hybrid execution

**Choice:** the planner estimates selectivity for equality WHERE
predicates from the catalog's live per-value counts
(`mmdb/query/planner.py:estimate_selectivity`) and picks filter-first
when that estimate is at or below `hybrid_selectivity_threshold`,
vector-first otherwise. `.set strategy filter_first|vector_first`
overrides this for direct A/B comparison.

**Alternative considered:** always run one fixed strategy; or pick based
on absolute candidate count rather than selectivity fraction.

**Tradeoff:** a fixed strategy is simpler, but picking one without
measurement is exactly the guessing we want to avoid -- the threshold
instead comes from `results/workload5_hybrid.csv` /
`results/workload5_hybrid.png`, which
test every camera value (selectivity from ~0.08% to ~50%) at all four
scale checkpoints. At 25k/50k/100k objects, filter-first beats
vector-first at `camera='dashcam'` (~1% selectivity: e.g. at 100k,
14.5ms vs. 43.5ms) and loses to it at `camera='drone'` (~10%: 135.5ms
vs. 11.7ms) -- consistently, at every one of those three scales.
`HYBRID_SELECTIVITY_THRESHOLD = 0.05` (`mmdb/config.py`) sits between
those two measured points. Only at the smallest checkpoint (~7k, real
data only) does the crossover sit higher (filter-first still edges out
vector-first at `drone`, 3.1ms vs. 3.5ms -- a difference small enough
that the 0.05 threshold's misclassification there costs almost nothing).

Because only 5 discrete camera selectivities were measured per scale,
this experiment *brackets* the crossover between `dashcam` (~1%) and
`drone` (~10%) at every scale with 25k+ objects -- it does not pin down
an exact value, and 0.05 is simply a point inside that bracket, not the
measured crossover itself.

**Why the crossover happens where it does:** measuring microseconds per
row actually processed (latency / candidates examined) isolates the
mechanism. The exact vector scan (`results/workload3_exact_similarity.csv`)
costs ~0.30-0.46us per row (mean 0.39us) at every scale, since it is one
vectorized numpy dot product over the whole live matrix with no per-row
Python work. Filter-first costs roughly 25x more per surviving row --
~5.8-16.2us, median 10.0us (computed as p50 latency / (selectivity x
image_count) from `results/workload5_hybrid.csv` and
`results/dataset_stats.csv`, excluding the tiny-N `spycam` cases where fixed
per-query overhead dominates the estimate rather than per-row cost) --
because each surviving row also pays a B+ tree RID fetch plus a heap
read plus a JSON deserialize (`mmdb/query/executor.py:
_metadata_candidates`), not just a dot product. Vector-first largely
avoids paying that per-row materialization cost for rows it never has to
look at: it fetches and checks candidates in ANN-similarity order only
until k survive the filter, rather than materializing every matching row
up front (reasoned from `run_vector_first` in `mmdb/query/executor.py`
-- this mechanism itself was not separately instrumented/measured). That
difference is also why the crossover moves with scale (previous
paragraph): filter-first's total cost scales with the *absolute number*
of surviving rows (selectivity x corpus size) at ~10us each, while
vector-first's scales with how many ANN-ranked candidates it takes to
find k matches, which does not grow nearly as fast with corpus size at
fixed selectivity -- so a single global threshold is a simplification
that favors the larger, more realistic scales over the smallest one.
Range predicates aren't represented in the per-value
counts, so they don't narrow the selectivity estimate -- documented
simplification; this only affects which plan gets *picked*, since every
plan re-checks every predicate on its output regardless.

## Handling of updates and deletions

**Choice:** `DELETE <id>` is a single-byte in-place patch of the
catalog's `deleted` flag, plus removing the corresponding entry from
both B+ trees and calling `mark_deleted` on every loaded ANN index for
that object's media type. There is no `UPDATE`; the query language has
no statement for it (per PROMPT.md's grammar) -- a logical update would
be DELETE followed by a fresh ingest, which naturally gets a new
object_id.

**Alternative considered:** physically compacting/removing the heap
record and rebalancing the B+ trees on delete.

**Tradeoff:** tombstoning is O(1) and the simplest correct option;
space from deleted records (and from the resulting underflowed B+ tree
nodes) is never reclaimed. At this project's scale (≤100k objects, and
deletes are a small fraction of the workload) the wasted space is
negligible compared to the complexity of implementing node merging/
redistribution, which the spec explicitly allows skipping if documented.

