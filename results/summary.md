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

## Workload 1: indexed vs. full scan (point lookup)

| scale | method | p50 (ms) | p95 (ms) | p50 cold page requests |
|---|---|---|---|---|
| 7k | index | 0.058 | 0.061 | 4.0 |
| 7k | scan | 7.296 | 15.959 | 62.0 |
| 25k | index | 0.103 | 0.350 | 4.0 |
| 25k | scan | 52.476 | 86.036 | 455.0 |
| 50k | index | 0.182 | 0.334 | 4.0 |
| 50k | scan | 106.277 | 184.726 | 851.0 |
| 100k | index | 0.238 | 0.292 | 5.0 |
| 100k | scan | 175.951 | 345.008 | 1432.0 |

## Workload 2: indexed vs. full scan, per camera (structured query)

Same 100 fixed timestamp thresholds reused for every camera and at every scale -- only camera (selectivity) and corpus size vary.

| scale | camera | selectivity | method | p50 (ms) | p95 (ms) | p50 cold page requests |
|---|---|---|---|---|---|---|
| 7k | spycam | 0.0008 | index | 0.055 | 0.070 | 5.0 |
| 7k | spycam | 0.0008 | scan | 26.257 | 27.472 | 211.0 |
| 7k | dashcam | 0.0137 | index | 0.216 | 0.400 | 33.0 |
| 7k | dashcam | 0.0137 | scan | 26.318 | 27.210 | 211.0 |
| 7k | drone | 0.1105 | index | 1.413 | 2.800 | 261.0 |
| 7k | drone | 0.1105 | scan | 26.500 | 26.781 | 211.0 |
| 7k | tablet | 0.3709 | index | 4.773 | 9.209 | 907.0 |
| 7k | tablet | 0.3709 | scan | 26.881 | 27.210 | 211.0 |
| 7k | phone | 0.5041 | index | 6.237 | 12.789 | 1193.0 |
| 7k | phone | 0.5041 | scan | 26.990 | 27.356 | 211.0 |
| 25k | spycam | 0.0007 | index | 0.117 | 0.153 | 13.0 |
| 25k | spycam | 0.0007 | scan | 101.450 | 115.454 | 750.0 |
| 25k | dashcam | 0.0113 | index | 0.752 | 1.447 | 124.0 |
| 25k | dashcam | 0.0113 | scan | 100.544 | 102.522 | 750.0 |
| 25k | drone | 0.1011 | index | 6.019 | 12.032 | 1132.0 |
| 25k | drone | 0.1011 | scan | 100.848 | 101.698 | 750.0 |
| 25k | tablet | 0.3872 | index | 24.210 | 49.517 | 4350.0 |
| 25k | tablet | 0.3872 | scan | 103.033 | 105.986 | 750.0 |
| 25k | phone | 0.4997 | index | 31.147 | 122.878 | 5536.0 |
| 25k | phone | 0.4997 | scan | 104.094 | 109.749 | 750.0 |
| 50k | spycam | 0.0009 | index | 0.197 | 0.280 | 27.0 |
| 50k | spycam | 0.0009 | scan | 209.138 | 213.382 | 1487.0 |
| 50k | dashcam | 0.0107 | index | 1.348 | 2.762 | 239.0 |
| 50k | dashcam | 0.0107 | scan | 210.256 | 214.116 | 1487.0 |
| 50k | drone | 0.1010 | index | 16.312 | 33.551 | 2366.0 |
| 50k | drone | 0.1010 | scan | 211.484 | 221.827 | 1487.0 |
| 50k | tablet | 0.3909 | index | 70.050 | 184.262 | 9096.0 |
| 50k | tablet | 0.3909 | scan | 213.640 | 255.540 | 1487.0 |
| 50k | phone | 0.4966 | index | 84.220 | 230.030 | 11424.0 |
| 50k | phone | 0.4966 | scan | 217.394 | 309.508 | 1487.0 |
| 100k | spycam | 0.0009 | index | 0.329 | 0.526 | 49.0 |
| 100k | spycam | 0.0009 | scan | 426.082 | 435.719 | 2963.0 |
| 100k | dashcam | 0.0103 | index | 2.629 | 7.294 | 479.0 |
| 100k | dashcam | 0.0103 | scan | 421.560 | 427.536 | 2963.0 |
| 100k | drone | 0.1000 | index | 39.661 | 102.754 | 4836.0 |
| 100k | drone | 0.1000 | scan | 423.576 | 455.773 | 2963.0 |
| 100k | tablet | 0.3920 | index | 158.431 | 347.892 | 18544.0 |
| 100k | tablet | 0.3920 | scan | 430.700 | 527.643 | 2963.0 |
| 100k | phone | 0.4968 | index | 197.988 | 443.415 | 23493.0 |
| 100k | phone | 0.4968 | scan | 433.020 | 542.522 | 2963.0 |

See `results/workload5_hybrid.png` for the filter-first/vector-first crossover and `results/workload4_recall.png` for ANN recall across scales.

## Observations

**The hybrid crossover point moves as the corpus grows.** For each scale, the lowest-selectivity camera where vector-first's p50 beats filter-first's p50:
- 7k: `tablet` (selectivity=0.3709) -- filter_first 17.07ms, vector_first 1.83ms
- 25k: `drone` (selectivity=0.1011) -- filter_first 20.60ms, vector_first 5.34ms
- 50k: `drone` (selectivity=0.1010) -- filter_first 57.50ms, vector_first 7.39ms
- 100k: `drone` (selectivity=0.1000) -- filter_first 135.53ms, vector_first 11.69ms

**The composite index reads fewer cold pages than a full scan only below a certain selectivity.** p50 cold page requests, index vs. scan, per camera, workload 2 (structured query), every scale (same fixed timestamp thresholds reused for every camera/scale):
- 7k, `spycam` (selectivity=0.0008): index 5 pages, scan 211 pages -- index wins
- 7k, `dashcam` (selectivity=0.0137): index 33 pages, scan 211 pages -- index wins
- 7k, `drone` (selectivity=0.1105): index 261 pages, scan 211 pages -- scan wins
- 7k, `tablet` (selectivity=0.3709): index 907 pages, scan 211 pages -- scan wins
- 7k, `phone` (selectivity=0.5041): index 1193 pages, scan 211 pages -- scan wins
- 25k, `spycam` (selectivity=0.0007): index 13 pages, scan 750 pages -- index wins
- 25k, `dashcam` (selectivity=0.0113): index 124 pages, scan 750 pages -- index wins
- 25k, `drone` (selectivity=0.1011): index 1132 pages, scan 750 pages -- scan wins
- 25k, `tablet` (selectivity=0.3872): index 4350 pages, scan 750 pages -- scan wins
- 25k, `phone` (selectivity=0.4997): index 5536 pages, scan 750 pages -- scan wins
- 50k, `spycam` (selectivity=0.0009): index 27 pages, scan 1487 pages -- index wins
- 50k, `dashcam` (selectivity=0.0107): index 239 pages, scan 1487 pages -- index wins
- 50k, `drone` (selectivity=0.1010): index 2366 pages, scan 1487 pages -- scan wins
- 50k, `tablet` (selectivity=0.3909): index 9096 pages, scan 1487 pages -- scan wins
- 50k, `phone` (selectivity=0.4966): index 11424 pages, scan 1487 pages -- scan wins
- 100k, `spycam` (selectivity=0.0009): index 49 pages, scan 2963 pages -- index wins
- 100k, `dashcam` (selectivity=0.0103): index 479 pages, scan 2963 pages -- index wins
- 100k, `drone` (selectivity=0.1000): index 4836 pages, scan 2963 pages -- scan wins
- 100k, `tablet` (selectivity=0.3920): index 18544 pages, scan 2963 pages -- scan wins
- 100k, `phone` (selectivity=0.4968): index 23493 pages, scan 2963 pages -- scan wins

**Selectivity below which the index reads fewer pages than the scan:** bracketed between the highest-selectivity camera where the index still wins and the lowest-selectivity camera where it doesn't, at each scale:
- 7k: index wins through `dashcam` (selectivity=0.0137), scan wins from `drone` (selectivity=0.1105) -- crossover bracketed in (0.0137, 0.1105]
- 25k: index wins through `dashcam` (selectivity=0.0113), scan wins from `drone` (selectivity=0.1011) -- crossover bracketed in (0.0113, 0.1011]
- 50k: index wins through `dashcam` (selectivity=0.0107), scan wins from `drone` (selectivity=0.1010) -- crossover bracketed in (0.0107, 0.1010]
- 100k: index wins through `dashcam` (selectivity=0.0103), scan wins from `drone` (selectivity=0.1000) -- crossover bracketed in (0.0103, 0.1000]
See `results/workload2_page_requests_vs_selectivity.png` for the 100k picture: scan's page cost is flat (it always reads the whole heap regardless of camera), while the index's rises with selectivity and crosses the scan's line within the bracket above. LIMIT is never pushed into either plan (`mmdb/query/executor.py:_metadata_candidates` always fetches and JSON-deserializes every predicate-matching row before `_rows_from_records` truncates to LIMIT at the end), so cost tracks predicate selectivity x corpus size, not the requested result count. The composite index is also not clustered with the heap, so RIDs returned in (camera, timestamp) order touch heap pages in close to random order -- above the bracketed selectivity, that cost exceeds a plain sequential scan's. Latency is still lower with the index at every camera and scale tested (`results/workload2_structured_query.csv`'s p50_ms column -- fewer rows are JSON-deserialized on average, even when more *pages* are touched), so this is a page-I/O finding, not a wall-clock one.
