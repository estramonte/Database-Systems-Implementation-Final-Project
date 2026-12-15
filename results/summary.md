# Results Summary

Generated entirely by `scripts/benchmark.py`; see `results/*.csv` for raw numbers and `results/environment.json` for hardware/software versions.

## Dataset at each scale checkpoint

| scale | total objects | images | audio | synthetic images | embeddings | storage (MB) |
|---|---|---|---|---|---|---|
| 7k | 6760 | 4880 | 1880 | 0 | 6760 | 876.1 |
| 25k | 25000 | 23120 | 1880 | 18240 | 25000 | 999.5 |
| 50k | 50000 | 48120 | 1880 | 43240 | 50000 | 1168.5 |
| 100k | 100000 | 98120 | 1880 | 93240 | 100000 | 1506.5 |

## Section 12 results table (exact scan / ANN A / ANN B / filter-first / vector-first)

| scale | method | p50 (ms) | p95 (ms) | Recall@10 | notes |
|---|---|---|---|---|---|
| 7k | Exact scan | 1.468 | 5.229 | 1.000 | baseline, 4880 candidates examined |
| 25k | Exact scan | 9.173 | 19.051 | 1.000 | baseline, 23120 candidates examined |
| 50k | Exact scan | 22.049 | 43.213 | 1.000 | baseline, 48120 candidates examined |
| 100k | Exact scan | 41.436 | 82.549 | 1.000 | baseline, 98120 candidates examined |
| 7k | ANN config A | 0.308 | 0.765 | 0.996 | vs. exact |
| 7k | ANN config B | 0.893 | 1.736 | 1.000 | vs. exact |
| 25k | ANN config A | 0.640 | 1.364 | 0.996 | vs. exact |
| 25k | ANN config B | 1.124 | 2.510 | 1.000 | vs. exact |
| 50k | ANN config A | 0.820 | 1.905 | 0.993 | vs. exact |
| 50k | ANN config B | 1.520 | 2.679 | 1.000 | vs. exact |
| 100k | ANN config A | 0.967 | 3.344 | 0.985 | vs. exact |
| 100k | ANN config B | 2.299 | 4.152 | 1.000 | vs. exact |
| 7k | filter_first (camera=spycam) | 0.089 | 0.094 | 1.000 | selectivity=0.0008, 100.0% returned <k |
| 7k | vector_first (camera=spycam) | 61.060 | 70.949 | 1.000 | selectivity=0.0008, 100.0% returned <k |
| 7k | filter_first (camera=dashcam) | 0.470 | 1.460 | 1.000 | selectivity=0.0137, 0.0% returned <k |
| 7k | vector_first (camera=dashcam) | 14.080 | 22.215 | 1.000 | selectivity=0.0137, 0.0% returned <k |
| 7k | filter_first (camera=drone) | 3.107 | 8.977 | 1.000 | selectivity=0.1105, 0.0% returned <k |
| 7k | vector_first (camera=drone) | 3.508 | 7.041 | 1.000 | selectivity=0.1105, 0.0% returned <k |
| 7k | filter_first (camera=tablet) | 17.074 | 28.429 | 1.000 | selectivity=0.3709, 0.0% returned <k |
| 7k | vector_first (camera=tablet) | 1.834 | 4.619 | 0.998 | selectivity=0.3709, 0.0% returned <k |
| 7k | filter_first (camera=phone) | 23.299 | 36.099 | 1.000 | selectivity=0.5041, 0.0% returned <k |
| 7k | vector_first (camera=phone) | 1.539 | 5.006 | 1.000 | selectivity=0.5041, 0.0% returned <k |
| 25k | filter_first (camera=spycam) | 0.208 | 0.217 | 1.000 | selectivity=0.0007, 0.0% returned <k |
| 25k | vector_first (camera=spycam) | 262.338 | 277.442 | 1.000 | selectivity=0.0007, 0.0% returned <k |
| 25k | filter_first (camera=dashcam) | 2.393 | 5.669 | 1.000 | selectivity=0.0113, 0.0% returned <k |
| 25k | vector_first (camera=dashcam) | 20.383 | 28.421 | 1.000 | selectivity=0.0113, 0.0% returned <k |
| 25k | filter_first (camera=drone) | 20.599 | 30.026 | 1.000 | selectivity=0.1011, 0.0% returned <k |
| 25k | vector_first (camera=drone) | 5.342 | 9.907 | 1.000 | selectivity=0.1011, 0.0% returned <k |
| 25k | filter_first (camera=tablet) | 82.473 | 207.671 | 1.000 | selectivity=0.3872, 0.0% returned <k |
| 25k | vector_first (camera=tablet) | 2.808 | 6.028 | 0.998 | selectivity=0.3872, 0.0% returned <k |
| 25k | filter_first (camera=phone) | 121.264 | 274.772 | 1.000 | selectivity=0.4997, 0.0% returned <k |
| 25k | vector_first (camera=phone) | 2.314 | 5.817 | 1.000 | selectivity=0.4997, 0.0% returned <k |
| 50k | filter_first (camera=spycam) | 0.664 | 3.207 | 1.000 | selectivity=0.0009, 0.0% returned <k |
| 50k | vector_first (camera=spycam) | 363.509 | 478.583 | 0.980 | selectivity=0.0009, 0.0% returned <k |
| 50k | filter_first (camera=dashcam) | 3.912 | 10.348 | 1.000 | selectivity=0.0107, 0.0% returned <k |
| 50k | vector_first (camera=dashcam) | 25.269 | 37.995 | 0.997 | selectivity=0.0107, 0.0% returned <k |
| 50k | filter_first (camera=drone) | 57.503 | 184.633 | 1.000 | selectivity=0.1010, 0.0% returned <k |
| 50k | vector_first (camera=drone) | 7.394 | 13.903 | 1.000 | selectivity=0.1010, 0.0% returned <k |
| 50k | filter_first (camera=tablet) | 267.043 | 426.289 | 1.000 | selectivity=0.3909, 0.0% returned <k |
| 50k | vector_first (camera=tablet) | 4.132 | 8.767 | 0.998 | selectivity=0.3909, 0.0% returned <k |
| 50k | filter_first (camera=phone) | 301.274 | 477.277 | 1.000 | selectivity=0.4966, 0.0% returned <k |
| 50k | vector_first (camera=phone) | 3.495 | 7.566 | 1.000 | selectivity=0.4966, 0.0% returned <k |
| 100k | filter_first (camera=spycam) | 0.619 | 2.230 | 1.000 | selectivity=0.0009, 0.0% returned <k |
| 100k | vector_first (camera=spycam) | 489.129 | 850.108 | 0.975 | selectivity=0.0009, 0.0% returned <k |
| 100k | filter_first (camera=dashcam) | 14.491 | 25.957 | 1.000 | selectivity=0.0103, 0.0% returned <k |
| 100k | vector_first (camera=dashcam) | 43.457 | 62.374 | 0.997 | selectivity=0.0103, 0.0% returned <k |
| 100k | filter_first (camera=drone) | 135.534 | 276.442 | 1.000 | selectivity=0.1000, 0.0% returned <k |
| 100k | vector_first (camera=drone) | 11.694 | 18.298 | 1.000 | selectivity=0.1000, 0.0% returned <k |
| 100k | filter_first (camera=tablet) | 498.832 | 722.410 | 1.000 | selectivity=0.3920, 0.0% returned <k |
| 100k | vector_first (camera=tablet) | 6.642 | 12.788 | 0.998 | selectivity=0.3920, 0.0% returned <k |
| 100k | filter_first (camera=phone) | 591.895 | 750.262 | 1.000 | selectivity=0.4968, 0.0% returned <k |
| 100k | vector_first (camera=phone) | 4.807 | 11.418 | 1.000 | selectivity=0.4968, 0.0% returned <k |

## Workload 1 & 2: indexed vs. full scan

| scale | workload | method | p50 (ms) | p95 (ms) | p50 cold page requests |
|---|---|---|---|---|---|
| 7k | point lookup | index | 0.058 | 0.061 | 4.0 |
| 7k | point lookup | scan | 7.296 | 15.959 | 62.0 |
| 25k | point lookup | index | 0.103 | 0.350 | 4.0 |
| 25k | point lookup | scan | 52.476 | 86.036 | 455.0 |
| 50k | point lookup | index | 0.182 | 0.334 | 4.0 |
| 50k | point lookup | scan | 106.277 | 184.726 | 851.0 |
| 100k | point lookup | index | 0.238 | 0.292 | 5.0 |
| 100k | point lookup | scan | 175.951 | 345.008 | 1432.0 |
| 7k | structured query | index | 1.573 | 10.187 | 272.0 |
| 7k | structured query | scan | 26.922 | 28.816 | 211.0 |
| 25k | structured query | index | 1.557 | 59.601 | 275.0 |
| 25k | structured query | scan | 102.566 | 108.102 | 750.0 |
| 50k | structured query | index | 4.390 | 216.897 | 520.0 |
| 50k | structured query | scan | 217.887 | 271.431 | 1487.0 |
| 100k | structured query | index | 25.328 | 346.000 | 2924.0 |
| 100k | structured query | scan | 426.967 | 679.358 | 2963.0 |

See `results/workload5_hybrid.png` for the filter-first/vector-first crossover and `results/workload4_recall.png` for ANN recall across scales.

## Observations

**The hybrid crossover point moves as the corpus grows.** For each scale, the lowest-selectivity camera where vector-first's p50 beats filter-first's p50:
- 7k: `tablet` (selectivity=0.3709) -- filter_first 17.07ms, vector_first 1.83ms
- 25k: `drone` (selectivity=0.1011) -- filter_first 20.60ms, vector_first 5.34ms
- 50k: `drone` (selectivity=0.1010) -- filter_first 57.50ms, vector_first 7.39ms
- 100k: `drone` (selectivity=0.1000) -- filter_first 135.53ms, vector_first 11.69ms

**The composite index's page-I/O advantage is not stable across scales.** p50 cold page requests, index vs. scan, workload 2 (structured query), every scale:
- 7k: index 272 pages, scan 211 pages (index/scan = 1.29) <- index touched *more* pages than the scan
- 25k: index 275 pages, scan 750 pages (index/scan = 0.37)
- 50k: index 520 pages, scan 1487 pages (index/scan = 0.35)
- 100k: index 2924 pages, scan 2963 pages (index/scan = 0.99)
LIMIT is never pushed into either plan (`mmdb/query/executor.py:_metadata_candidates` always fetches and JSON-deserializes every predicate-matching row before `_rows_from_records` truncates to LIMIT at the end), so this ratio tracks pure predicate selectivity x corpus size, not the requested result count. The composite index is also not clustered with the heap, so RIDs returned in (camera, timestamp) order touch heap pages in close to random order -- on a small table, or for a common camera value, that cost approaches (and here, once, exceeds) a plain sequential scan's. Latency is still lower with the index at every scale (fewer rows are JSON-deserialized on average across the sampled queries), so the ratio above is a page-I/O story, not a wall-clock one -- see workload1/2's p50_ms columns. The ratio is also not monotonic in scale: each checkpoint's 120 structured-query camera values are drawn from one continuing (not re-seeded) RNG stream, so which camera values happen to be sampled -- not just corpus size -- shifts the p50 some between checkpoints (e.g. the 100k sample happened to draw relatively fewer of the cheap `dashcam` queries and more of the costlier `drone` ones than 50k's did).
