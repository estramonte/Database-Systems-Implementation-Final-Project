# Design Decisions

Each section records a decision: the choice, the alternative considered, the
tradeoff, and, where one exists, the measured evidence in `results/`. All
numbers come from the 5k / 10k / 25k scale checkpoints built by
`scripts/ingest.py` and measured by `scripts/benchmark.py`.

> **History.** An earlier version of this project used CIFAR-10 images and
> ESC-50 audio, with invented camera/speaker/timestamp metadata and
> synthetic records to grow the catalog to 50k and 100k objects. It was
> replaced by the real Southern California wildlife dataset described below.
> That version's code, results and decisions are preserved at git tag
> `cifar-version`; nothing in this file refers to its numbers.

## Dataset

Every object and every metadata value is real.

- **Images:** research-grade iNaturalist observations inside one box
  (lat 32.5 to 34.5, lng -120.5 to -117.0), each with a CC0, CC BY or
  CC BY-NC photo and open (unobscured) coordinates. The photo stored is
  iNaturalist's "small" size (longest side 240 px), mean ~39 KB (derived
  from `media_storage_bytes` in `results/dataset_stats.csv`).
- **Audio:** Xeno-canto recordings of quality A or B in the same box,
  60 s or shorter, stored as downloaded (mostly MP3; mean ~750 KB derived
  the same way).

| checkpoint | images | audio | total |
|---|---:|---:|---:|
| 5k | 5,000 | 2,267 | 7,267 |
| 10k | 10,000 | 2,267 | 12,267 |
| 25k | 25,000 | 2,267 | 27,267 |

There are also 20 photos and 10 clips held out in `queries/`; they are
never ingested and are used only as query inputs.

## Why taxon_group is the indexed attribute

**Choice:** the composite B+ tree indexes `taxon_group` (with
`media_type` and `timestamp`; see the next section). For images this is
iNaturalist's iconic taxon (13 values, e.g. `Plantae`, `Aves`,
`Amphibia`). For audio it is mapped from Xeno-canto's recording group
(`Aves`, `Amphibia`, `Mammalia`, `Insecta`, or `Unknown`).

**Alternatives considered:** `species` (real, but thousands of values,
most with only a handful of objects), or a location bucket.

**Tradeoff:** the index-vs-scan and filter-vs-vector experiments need an
equality attribute whose values span a wide range of selectivities.
`taxon_group` does this naturally, because the box's observation mix is
heavily skewed. At 25k the image selectivities run from Protozoa 0.03%
and Amphibia 0.53% up to Aves 30.7% and Plantae 33.8%. That gives the
benchmark seven measured selectivity points per scale without inventing
anything. It is also the one categorical field both sources share with
the same meaning, so `FIND AUDIO WHERE taxon_group = 'Amphibia'` and
`FIND IMAGE WHERE taxon_group = 'Amphibia'` mean the same thing.
`species` remains queryable through the scan path. It is too sparse to
be a useful index key for these experiments.

The image pool keeps the box's real taxon mix. `scripts/download_data.py`
allocates the 25,000-image quota across the 13 iconic taxa in proportion
to their share of the 3,641,214 research-grade observations in the box
(largest-remainder rounding). It then spreads each taxon's quota across
year windows and random `id_above` jumps, so no single prolific observer
or season dominates. Protozoa (7 images at 25k) is in the catalog but is
not benchmarked: its p50 would rest on a handful of rows.

## Composite index key: (media_type, taxon_group, timestamp)

**Choice:** the composite key is 25 bytes: a 1-byte media type code, then
`taxon_group` as 16 bytes of NUL-padded ASCII, then an 8-byte biased
signed timestamp (`mmdb/btree/keys.py`). Fixed-width byte strings sort
correctly with plain `bytes` comparison, so the tree still needs no
type-aware comparator. A `FIND IMAGE WHERE taxon_group = 'X'` range scan
runs from `(image, X, min)` to `(image, X, max)`
(`taxon_group_prefix_range`), so it touches only that media type's
entries.

**Alternative considered (and shipped first):** the 24-byte key
`(taxon_group, timestamp)` shared by both media types, with the executor
discarding the other type's rows after fetching them.

**Why it changed:** because `taxon_group` is shared, the 24-byte key
interleaved image and audio entries. At 5k,
`FIND IMAGE WHERE taxon_group = 'Amphibia'` read **418** index entries
(23 image + 395 audio) to return 23 images, and fetched a heap row for
each. With the media type prefix, the same query examines **23** entries
and makes 26 buffer-pool page requests (measured on the 5k checkpoint).
`tests/test_engine.py::test_image_index_lookup_never_reads_audio_entries`
records every key the range scan visits and asserts that each one starts
with the image code. `tests/test_indexes.py` checks the same separation
at the index level.

**Cost of the extra byte:** node capacity is derived from the key width
(`mmdb/btree/node.py`). Going from 24 to 25 bytes lowers leaf capacity
from 136 to 131 entries and internal capacity from 145 to 140 keys
(`(4096-7)//(key+6)` and `(4096-7-4)//(key+4)`). That is about 4% lower
fan-out. At 25k the composite tree is 302 pages
(`results/dataset_stats.csv`, `index_size_bytes_taxon_group_timestamp.btree`),
and the change does not add a level at any checkpoint. The executor still
re-checks `media_type` on every fetched row, as defense in depth. With
the new key that check can no longer reject anything.

## Selectivity estimate: per media type (bug fix)

**Bug:** `estimate_selectivity` divided the count of objects with the
predicate value *across both media types* by the count of the queried
media type. When the indexed attribute existed only on images (the earlier
dataset), that was harmless. Once
`taxon_group` became shared, audio matches inflated image estimates. At
5k, image `Aves` was estimated at 0.6834 (1,556 images + 1,861 clips over
5,000 images) instead of 0.3112. Image `Amphibia` was estimated at 0.0836
instead of 0.0046, which is above the current 0.08 threshold, so the
planner would have picked vector-first for one of the most selective
predicates in the dataset.

**Fix:** the catalog keeps per-value counts per media type
(`Catalog.value_counts_by_media`), and the numerator and the denominator
both count only the queried media type (`mmdb/query/planner.py`).
`tests/test_engine.py` covers it with a catalog whose audio and images
share a `taxon_group` value.

## Shared lat/lng box and obscured coordinates

**Choice:** both sources are queried with the same box (`scripts/adapters.py:BOX`,
lat 32.5 to 34.5, lng -120.5 to -117.0, roughly Santa Barbara to the
Mexican border and inland to the Inland Empire). A `lat`/`lng` predicate
therefore means the same thing for images and audio, and any sub-box (the
demo uses Orange County, lat 33.4 to 33.95, lng -118.12 to -117.41)
selects from both modalities over the same ground.

**Obscured coordinates are excluded.** iNaturalist obscures the location
of threatened taxa and of observers who opt in, replacing it with a
random point in a ~0.2 degree cell. An obscured point can fall outside
the box, or on the wrong side of a sub-box edge, so it would make
geographic predicates return wrong answers. The sampler asks only for
`geoprivacy=open` and `taxon_geoprivacy=open`, and `adapters.inat_record`
also rejects any record the API still marks `obscured`. The cost is a
small bias: sensitive species are under-represented. For audio, a
recording without coordinates, or outside the box, is rejected
(`adapters.xc_reject_reason`). The adapter checks no obscuring flag for
Xeno-canto, so audio coordinates are used as published.

## Real-only scaling

**Choice:** the scale checkpoints are nested subsets of one real
25,000-image stratified sample. The sample is shuffled once (seed 513),
and 5k and 10k are its first 5,000 and 10,000 images. Audio is the same
2,267 clips at every checkpoint, and the benchmarks are image-only.

**Alternative considered:** growing the catalog with generated or
perturbed records to reach 50k or 100k objects, as the earlier version
did.

**Tradeoff:** generated records would make the top scale larger, but
every number above the real-data size would then measure the generator,
not the data: its metadata distribution, and embeddings with no real
neighborhood structure. Nested real subsets keep each checkpoint's taxon
mix close to the box's (for example, image Aves is 31.1%, 30.4% and 30.7%
at 5k, 10k and 25k), so cross-scale differences come from corpus size,
not a changing mix. The cost is a smaller top scale (25k images rather
than 100k), bounded by what could be fetched at iNaturalist's 1
request/second limit.

## Whole-clip audio, at most 60 s (spec section 9: long audio)

**Choice:** each audio object is one whole Xeno-canto recording with one
embedding. Recordings over 60 s are not ingested. The API reported 3,015
quality A/B recordings in the box; **738** were longer than 60 s and were
dropped, leaving 2,267 ingested clips plus 10 held out. None failed to
download. Ingested clips' listed lengths run from 1 s to 60 s. The cap
lives in
`adapters.MAX_AUDIO_SECONDS`, and the drop count is recorded in each
scale's `dataset_stats.json` and in `results/dataset_stats.csv`
(`audio_excluded_over_60s`).

**Alternative considered:** windowing: cutting long recordings into
fixed segments (for example 5 to 10 s), each with its own embedding,
plus a parent link so that results resolve to the recording.

**Why not windowing:**

- **Result model.** Windowing turns one object into N searchable units.
  Every plan (exact, ANN, filter-first, vector-first) would need a
  segment-to-parent layer and a rule for merging several hits from one
  recording. The catalog's one object, one embedding model would no
  longer hold.
- **Index size.** The 738 long recordings would contribute many segments
  each, enough to outweigh the 2,267 short clips in the vector indexes.
- **Embedding.** MFCC mean+std summarizes a whole clip. Up to 60 s it
  still describes the dominant caller. Over longer recordings (dawn
  choruses, multi-species soundscapes) it would average unrelated sounds
  together, which is the case windowing exists to solve.

**Cost:** the catalog under-represents long recordings, which on
Xeno-canto skew toward soundscapes and long song bouts. Queries about
those can only match their shorter cousins.

## Audio embedding check (raw vs. standardized MFCC)

**Question:** top audio matches all score around 0.99 cosine, which
suggests the raw 80-d MFCC mean+std vectors share a large common offset.
Would z-scoring each dimension (corpus mean and std) before L2
normalization retrieve better?

**Method:** 200 ingested clips drawn with a fixed seed. For each, an
exact top-5 search over all 2,267 ingested clips, excluding the clip
itself. The script recomputed the raw MFCC features, and its
current-variant vectors match the ingested ones (maximum absolute
difference 1.5e-7).

| measure | current (raw, L2) | standardized |
|---|---:|---:|
| (a) top-5 neighbors with the same species | **0.345** | **0.388** |
| (b) Amphibia clips (47 in the sample): top-5 neighbors that are Amphibia | 1.000 | 1.000 |
| (b) same, over all 395 Amphibia clips | 0.991 | 0.994 |
| (c) top-1 cosine: min / p5 / median / p95 / max | 0.943 / 0.986 / 0.997 / 1.000 / 1.000 | 0.466 / 0.646 / 0.846 / 0.971 / 1.000 |
| (c) top-1 cosine std | 0.0065 | 0.1102 |
| mean cosine of a clip to the corpus | 0.921 | 0.009 |

Chance baselines: picking 5 random neighbors gives (a) 0.048 and (b)
0.174, since Amphibia is 17.4% of the audio and Aves about 82%. A paired
bootstrap on (a) gives standardized minus current = +0.043, 95% CI
[0.019, 0.069]. Standardizing improved 39 clips, worsened 21, and left
140 unchanged.

**Decision: not adopted.** The adoption rule was "clearly better on (a)
*and* (b)". It is better on (a) by a modest but non-zero margin. It is
not better on (b): both variants are at or near ceiling, because 393 of
the 395 Amphibia clips are California Red-legged Frog recordings from a
single contributor (the San Diego Natural History Museum), which any
embedding separates easily from birdsong.

**What the check does establish:** the offset hypothesis is right. The
raw vectors are dominated by a shared component (mean cosine to the
corpus 0.92), which is why scores are compressed near 1.0. Removing it
spreads the scores out (top-1 std 0.0065 to 0.110) but barely changes
the rankings. A reader should therefore treat an audio score of 0.99 as
"near the top of this corpus", not as "nearly identical", and compare
scores only within one result list. The ingested audio embeddings are
unchanged.

## Media storage strategy

**Choice:** media payloads live as individual files under
`data/media/{image,audio}/`. The catalog stores only `physical_location`
(a relative path) and `size`. Metadata and embeddings live in our own
on-disk structures (heap file and vector files).

**Alternative considered:** store small payloads inline in the catalog,
keeping only large files external.

**Tradeoff:** even the smallest payloads here do not fit a 4 KB page.
Photos average ~39 KB, and clips run from ~60 KB to over 7 MB (a 51 s
uncompressed WAV). Inlining would require spanning records, so plain
files are simpler. This also matches how real systems treat large objects
(a BLOB as a file reference), and it keeps the catalog record small and
the header fixed-width.

## Metadata representation

**Choice:** the catalog is our own heap file of 4 KB slotted pages
(`mmdb/storage/page.py`, `mmdb/storage/heap_file.py`). Each record has a
fixed 35-byte header, followed by two variable-length fields:
`physical_location` and a JSON blob of source-specific metadata. The
header holds `object_id`, `media_type`, `deleted`, one reserved byte,
`size`, `timestamp` and `vector_slot`. The reserved byte is always 0; it
kept the earlier layout's offsets intact.

The JSON holds `taxon_group`, `species`, `lat` and `lng` for both media
types; `width` and `height` for images; and `quality`, `call_type` and
`duration` for audio. It averages ~113 to 119 bytes (maximum 177) at
every checkpoint. `species` and `call_type` are truncated to 60 and 40
characters, and ingest rejects any metadata over 1,024 bytes, so a record
can never approach the no-overflow page limit.

**Alternative considered:** pre-declaring every metadata column at fixed
offsets.

**Tradeoff:** a fully fixed-width record is cheaper to scan, but the two
sources have different schemas. JSON keeps the schema open, at the cost
of deserializing JSON for every scanned row and every row a plan
materializes. The header is fixed-width so that `DELETE` can flip the
`deleted` byte in place (`HeapFile.patch_bytes`).

## Timestamps

**Choice:** `timestamp` is UTC epoch seconds of when the organism was
observed or recorded, not when it was uploaded.

- **iNaturalist:** `time_observed_at` when present, otherwise 00:00 UTC
  on the observed date.
- **Xeno-canto:** the published date and time, interpreted in
  America/Los_Angeles (all recordings are in the box). An unknown time
  becomes 00:00. A `00` month or day becomes `01`. A record with no
  usable year is rejected.

The biased 8-byte key encoding keeps pre-1970 recordings sorting
correctly. `tests/test_indexes.py` covers negative timestamps.

## Caching strategy

**Choice:** a single LRU buffer pool (`mmdb/storage/buffer_pool.py`),
shared by the catalog heap file and both B+ trees and keyed by
`(file_key, page_id)`. It is write-back, with capacity counted in pages
(default 800, ~3.2 MB). Every page access increments `logical_requests`,
and misses increment `physical_reads`. `clear()` simulates a cold start
for the benchmark's page counts; latency is measured warm.

**Alternative considered:** a separate pool per file, or no pooling.

**Tradeoff:** a single pool is what makes "page requests" one comparable
number across plans. The working set is real competition for it: at 25k
the heap is 1,219 pages (`data/scales/25k/catalog/catalog.heap`), and the
two B+ trees add 187 + 302 pages, about 1,700 pages in total, twice the
default capacity. A full scan evicts the trees' pages. The benchmark's
`clear()`-before-each-query cold measurement
(`scripts/benchmark.py:run_planned_cold`) isolates each plan's own page
cost from that competition.

## Indexed attributes and traditional index structure

**Choice:** one hand-written B+ tree (`mmdb/btree/btree.py`) with two
instances. One is a unique index on `object_id` (8-byte key, 292 entries
per leaf). The other is the composite `(media_type, taxon_group,
timestamp)` index described above. Both media types are in both trees.

**Alternative considered:** a hash index for `object_id`, or a
single-column `taxon_group` index with timestamp filtering left to the
post-filter.

**Tradeoff:** a hash index would give O(1) point lookups but cannot serve
range scans. Workload 2's predicate (`taxon_group = X AND timestamp >=
T`) needs the composite key's range capability, and one tree
implementation keeps the hand-written storage code smaller. Measured: a
`GET` costs 4 cold page requests (tree header, root, leaf, heap page) at
all three checkpoints, versus a p50 of 120 / 253 / 529 pages for a scan
that stops at the match (`results/workload1_point_lookup.csv`). The
executor narrows the composite range with the tightest AND-combined
timestamp bound in the WHERE clause, then re-checks every predicate on
every fetched row, so an imprecise bound can only cost work, never
correctness.

## Workload 2 and 5 query generation: per taxon_group, fixed seeds

**Choice:** workloads 2 and 5 report results separately for each of seven
groups: Amphibia, Actinopterygii, Mammalia, Mollusca, Insecta, Aves and
Plantae. That covers selectivity from ~0.5% to ~34%. Workload 2 uses 100
timestamp thresholds per group, the same at every scale. They are
quantiles of the 25k pool's real timestamps, at levels drawn once from
`np.random.default_rng(20261215)`, which spans 2007-03-15 to 2026-11-04,
so every threshold falls where data actually is. Workload 5 runs the 20
held-out photos against every group.

**Alternative considered:** fixed calendar thresholds, or one mixed query
set per scale with the group drawn at random.

**Tradeoff:** fixed calendar thresholds silently become all-match or
no-match if they fall outside the data's range, and a mixed set's
aggregate number depends on which groups happened to be drawn. Reporting
per group, with the same thresholds at every scale, means each number
changes only with corpus size. The cost is seven times the queries.

**Workload 2 measured result** (`results/workload2_structured_query.csv`,
`results/workload2_page_requests_vs_selectivity.png`): the scan's cold
page cost is flat at the heap size (335 / 555 / 1,219 pages at 5k / 10k /
25k), whatever the predicate. The index's cost grows with selectivity:

- At 25k it goes from 70 pages (Amphibia) to 4,161 (Plantae). It reads
  more pages than the scan for large groups because the index is not
  clustered: each matching RID can land on a different heap page.
- At every checkpoint the index wins through Mollusca (selectivity ~4.8%)
  and loses from Insecta (~14.4 to 15.0%). The page-count crossover is
  bracketed in **(0.0484, 0.1444]** at 25k, and in nearly the same
  interval at 5k and 10k.
- Latency tells a different story. The index's p50 is lower than the
  scan's in all 21 (group, scale) cells, because the scan deserializes
  JSON for every row while the index deserializes only matching rows. The
  page-count crossover is an I/O finding, not a wall-clock one.

## Filter-first vs. vector-first hybrid execution, and the threshold

**Choice:** for `WHERE ... SIMILAR TO ...`, the planner estimates the
equality predicates' selectivity from the per-media-type value counts. It
picks filter-first (exact similarity over the filtered rows) when the
estimate is at or below `HYBRID_SELECTIVITY_THRESHOLD`, and vector-first
(ANN, then filter, with overfetch) otherwise. `.set strategy` overrides
the choice.

**Measured** (`results/workload5_hybrid.csv`, `results/workload5_hybrid.png`;
p50 ms, 19 timed queries per cell):

| group | sel. @25k | 5k ff / vf | 10k ff / vf | 25k ff / vf |
|---|---:|---:|---:|---:|
| Amphibia | 0.0053 | 0.26 / 36.1 | 0.38 / 71.4 | 0.92 / 168.6 |
| Actinopterygii | 0.0119 | 0.42 / 36.6 | 0.73 / 71.0 | 1.91 / 99.7 |
| Mammalia | 0.0332 | 0.99 / 20.0 | 2.07 / 22.5 | 7.25 / 47.1 |
| Mollusca | 0.0484 | 1.56 / 20.8 | 3.12 / 38.7 | 12.4 / 46.3 |
| Insecta | 0.1444 | 4.59 / 13.4 | 15.5 / 14.6 | 46.5 / 27.3 |
| Aves | 0.3073 | 16.2 / 3.90 | 29.8 / 4.49 | 89.3 / 6.07 |
| Plantae | 0.3382 | 22.7 / 11.4 | 32.0 / 14.7 | 111.3 / 45.3 |

Filter-first wins through Mollusca and vector-first wins from Insecta at
10k and 25k. That brackets the crossover in (0.0486, 0.1500] at 10k and
(0.0484, 0.1444] at 25k. At 5k it sits higher, in (0.1476, 0.3112].

**Threshold: `HYBRID_SELECTIVITY_THRESHOLD = 0.08`** (`mmdb/config.py`).
This is **a point inside the measured bracket, not a measured
crossover.** With only seven discrete selectivities per scale, the
experiment can only say that the crossover lies somewhere between
Mollusca and Insecta. 0.08 is the geometric midpoint of the bracket
shared by 10k and 25k (sqrt(0.0486 x 0.1444) = 0.084), rounded down. It
was fixed from the bracket alone, before running any query against it.
It was not tuned to make a workload look better, and nothing between
0.0486 and 0.1444 was measured, so any value in that interval is equally
supported. The threshold changed from 0.05, the previous dataset's value,
which also sits inside the 10k and 25k bracket. 0.08 is centered in this
dataset's bracket rather than inherited.

**Where the single threshold is wrong:** at 5k, 0.08 sends Insecta
(14.8%) to vector-first at 13.35 ms when filter-first would take 4.59 ms.
A single global threshold favors the larger checkpoints. Filter-first's
cost grows with the absolute number of matching rows (selectivity x
corpus size), while vector-first's grows much more slowly with corpus
size, so the crossover drifts down as the corpus grows.

**Why the crossover sits where it does** (`results/per_row_cost.csv`):

- The exact vector scan costs 0.23 to 0.51 µs per row: one numpy matrix
  product, with no per-row Python work.
- Filter-first costs 6.2 to 13.5 µs per surviving row. That is a
  composite-index RID, a heap read and a JSON deserialize per row, about
  25x the scan's per-row cost.
- Vector-first pays that materialization cost only for the ANN-ranked
  candidates it examines until k survive the filter.

**Caveat about the query set:** vector-first's cost depends on how many
ANN candidates it must examine before k pass the filter. That depends on
whether the query photo resembles the group, not only on the group's
size. 9 of the 20 held-out query photos are birds, and none are
amphibians. This is part of why vector-first is fastest for Aves and
slowest for Amphibia, and why the vector-first curve is not monotone in
selectivity (Mollusca at 10k, Plantae at every scale). The bracket is
therefore specific to a realistic query mix, not a property of
selectivity alone. ANN recall in workload 5 stayed at or above 0.958 in
every cell, and no cell returned fewer than k results.

**Limitation: lat/lng ranges do not lower the estimate.** Only equality
predicates have per-value counts, so range predicates (`lat`, `lng`,
`timestamp`, `duration`) contribute nothing.

- `FIND IMAGE WHERE lat >= 33.4 AND lat <= 33.95 AND lng >= -118.12 AND
  lng <= -117.41 SIMILAR TO ...` (the Orange County box) is estimated at
  **1.0** and always goes to vector-first.
- Here that happens to be the right plan: the box holds 5,749 of 25,000
  images (23%), and forced filter-first took ~154 ms against ~6 ms in the
  demo run.
- A box small enough to fall under the threshold would still be estimated
  at 1.0, and would be sent to vector-first when filter-first would be
  cheaper.
- A selectivity estimate for ranges needs per-field histograms, which the
  catalog does not keep.

Correctness is unaffected, since every plan re-checks every predicate on
its output, and adding an equality predicate (for example `taxon_group`)
restores a useful estimate.

## Page / node organization

**Choice:** one B+ tree node per 4 KB page, with a 7-byte header
`(node_type, num_keys, next_leaf)` followed by fixed-width entries:
`[key, RID]` in leaves and `[key, child]` in internal nodes
(`mmdb/btree/node.py`). The order is derived from the page size and key
width rather than fixed.

**Alternative considered:** larger nodes spanning several pages.

**Tradeoff:** one node per page means every access, heap or tree, goes
through the same buffer pool unit, so page requests are comparable
across access methods. Larger nodes would mean flatter trees, at the
cost of that uniformity.

## Vector similarity metric

**Choice:** cosine similarity everywhere (exact and ANN), computed as a
dot product because every stored vector is L2-normalized at ingest. The
query vector is normalized the same way.

**Alternative considered:** Euclidean distance, or a raw inner product.

**Tradeoff:** CLIP and MFCC summary vectors are conventionally compared
by direction, and normalizing once makes the exact baseline a single
`matrix @ query` call. For the audio caveat (compressed scores), see the
audio embedding check above.

## Embedding inference device

**Choice:** `sentence-transformers` loads `clip-ViT-B-32` with
`device="cpu"`, and ingest embeds images in batches of 32 (about 50
images/s, so the 25k pool takes about 8 minutes once and is cached in
`data/embeddings/`).

**Alternative considered:** Apple's MPS backend, which the library
selects by default.

**Tradeoff:** on this machine's torch build, the first linear layer run
on MPS aborts the process with an uncaught Objective-C exception
(`-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`),
below the Python exception layer. Correctness beats GPU speed for a
one-time, cached pass.

## Use of external libraries

**Choice:** `sentence-transformers` (`clip-ViT-B-32`) for image
embeddings, `librosa` (40 MFCCs, mean+std, 80-d) for audio, `hnswlib`
for ANN, `numpy` for exact search, `psutil` for memory measurement and
`matplotlib` for plots. Everything the spec counts as "the database" is
hand-written: storage, buffer pool, heap file, both B+ trees, the query
language, the planner and the exact vector scan.

**Alternative considered:** a from-scratch embedder, or faiss IVF.

**Tradeoff:** the assignment permits libraries for decoding, embedding
and ANN. Faiss is heavier to install on Apple Silicon, and IVF needs a
training step before vectors can be added.

## ANN structure and parameters

**Choice:** hnswlib with two fixed configurations, as the spec requires:

- A: M=16, ef_construction=100, ef_search=32.
- B: M=32, ef_construction=200, ef_search=128.

hnswlib labels are our `object_id`s, so `mark_deleted` needs no
translation table.

**Alternative considered:** IVF/IVFFlat.

**Tradeoff:** HNSW supports incremental `add_items` and needs no training
step, at the cost of graph-link memory. The cost is measurable: at 25k
the image indexes take 54.9 MB (A) and 58.1 MB (B), against 51.2 MB for
the raw vectors (`results/dataset_stats.csv`).

**Measured** (`results/workload4_ann_vs_exact.csv`):

- Config A's recall@10 against exact search is 1.000 / 0.995 / 0.989 at
  5k / 10k / 25k, with p50 0.53 to 0.83 ms.
- Config B holds 1.000 at every scale, with p50 1.37 to 1.44 ms.
- Exact search's p50 is 1.16 / 5.08 / 9.71 ms
  (`results/workload3_exact_similarity.csv`).

## Handling of updates and deletions

**Choice:** `DELETE <id>` is a one-byte in-place patch of the catalog's
`deleted` flag. It also removes the object's entries from both B+ trees
and calls `mark_deleted` on each loaded ANN index for its media type.
There is no `UPDATE`; a logical update is a DELETE plus a fresh ingest.

**Alternative considered:** physically removing the record and
rebalancing the trees.

**Tradeoff:** tombstoning is O(1) and simple. Space from deleted records
and underflowed nodes is never reclaimed, which the spec allows if it is
documented. Deletes are a small fraction of this workload.

## Licensing and attribution

**Choice:** only openly licensed media are ingested. `data/ATTRIBUTION.csv`
(written by `scripts/download_data.py`, 27,297 rows: 27,267 ingested plus
30 held out) records, for every file, the source, source id, creator,
license and source URL.

- **Images:** CC0, CC BY or CC BY-NC (the iNaturalist photo license
  filter). Most of the pool, including reserves, is CC BY-NC (23,895 of
  26,764 records), then CC BY (2,230) and CC0 (639).
- **Audio:** every Xeno-canto recording carries a Creative Commons
  license. Most are BY-NC-SA (1,495 at 4.0 and 224 at 3.0), then BY-NC
  4.0 (401), BY-NC-ND (101 at 4.0 and 46 at 2.5) and BY-SA 4.0 (10).

Media files are stored as downloaded, so no-derivatives files are not
modified. The one transcoded file is `queries/sample.wav`, re-encoded
from XC778489, which is BY-NC-SA. Its credit and those of `query.jpg` are
in `README.md`. Embeddings are derived numeric features, used only inside
this coursework system.

**Alternative considered:** allowing all licenses, including
all-rights-reserved photos.

**Tradeoff:** the license filter shrinks the candidate pool, but every
stored file can be credited and kept for non-commercial coursework use.
The media, raw API responses and attribution file are git-ignored and
are not redistributed with the code.
