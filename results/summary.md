# Results Summary

Generated entirely by `scripts/benchmark.py`; see `results/*.csv` for raw numbers and `results/environment.json` for hardware/software versions. All objects are real (iNaturalist photos, Xeno-canto clips); the image checkpoints are nested subsets of one fetched pool, and the audio set is the same at every checkpoint. Workloads are image-only.

## Dataset at each scale checkpoint

| scale | total objects | images | audio | embeddings | metadata (KB) | storage (MB) | audio clips excluded (> 60 s) |
|---|---|---|---|---|---|---|---|
| 5k | 7267 | 5000 | 2267 | 7267 | 950.1 | 1928.9 | 738 |
| 10k | 12267 | 10000 | 2267 | 12267 | 1557.8 | 2160.1 | 738 |
| 25k | 27267 | 25000 | 2267 | 27267 | 3383.0 | 2852.0 | 738 |

## Section 12 results table (exact scan / ANN A / ANN B / filter-first / vector-first)

| scale | method | p50 (ms) | p95 (ms) | Recall@10 | notes |
|---|---|---|---|---|---|
| 5k | Exact scan | 1.164 | 2.650 | 1.000 | baseline, 5000 candidates examined |
| 10k | Exact scan | 5.079 | 10.279 | 1.000 | baseline, 10000 candidates examined |
| 25k | Exact scan | 9.714 | 15.336 | 1.000 | baseline, 25000 candidates examined |
| 5k | ANN config A | 0.533 | 1.088 | 1.000 | vs. exact |
| 5k | ANN config B | 1.372 | 2.003 | 1.000 | vs. exact |
| 10k | ANN config A | 0.678 | 1.534 | 0.995 | vs. exact |
| 10k | ANN config B | 1.444 | 2.602 | 1.000 | vs. exact |
| 25k | ANN config A | 0.834 | 4.008 | 0.989 | vs. exact |
| 25k | ANN config B | 1.381 | 4.983 | 1.000 | vs. exact |
| 5k | filter_first (taxon_group=Amphibia) | 0.256 | 0.518 | 1.000 | selectivity=0.0046, 0.0% returned <k |
| 5k | vector_first (taxon_group=Amphibia) | 36.059 | 68.993 | 1.000 | selectivity=0.0046, 0.0% returned <k |
| 5k | filter_first (taxon_group=Actinopterygii) | 0.417 | 1.056 | 1.000 | selectivity=0.0104, 0.0% returned <k |
| 5k | vector_first (taxon_group=Actinopterygii) | 36.603 | 74.252 | 1.000 | selectivity=0.0104, 0.0% returned <k |
| 5k | filter_first (taxon_group=Mammalia) | 0.992 | 2.955 | 1.000 | selectivity=0.0304, 0.0% returned <k |
| 5k | vector_first (taxon_group=Mammalia) | 20.036 | 56.370 | 1.000 | selectivity=0.0304, 0.0% returned <k |
| 5k | filter_first (taxon_group=Mollusca) | 1.563 | 4.879 | 1.000 | selectivity=0.0484, 0.0% returned <k |
| 5k | vector_first (taxon_group=Mollusca) | 20.841 | 39.297 | 1.000 | selectivity=0.0484, 0.0% returned <k |
| 5k | filter_first (taxon_group=Insecta) | 4.589 | 11.559 | 1.000 | selectivity=0.1476, 0.0% returned <k |
| 5k | vector_first (taxon_group=Insecta) | 13.354 | 29.951 | 1.000 | selectivity=0.1476, 0.0% returned <k |
| 5k | filter_first (taxon_group=Aves) | 16.200 | 24.617 | 1.000 | selectivity=0.3112, 0.0% returned <k |
| 5k | vector_first (taxon_group=Aves) | 3.899 | 31.646 | 1.000 | selectivity=0.3112, 0.0% returned <k |
| 5k | filter_first (taxon_group=Plantae) | 22.727 | 31.449 | 1.000 | selectivity=0.3376, 0.0% returned <k |
| 5k | vector_first (taxon_group=Plantae) | 11.374 | 43.164 | 1.000 | selectivity=0.3376, 0.0% returned <k |
| 10k | filter_first (taxon_group=Amphibia) | 0.376 | 1.150 | 1.000 | selectivity=0.0046, 0.0% returned <k |
| 10k | vector_first (taxon_group=Amphibia) | 71.380 | 102.782 | 1.000 | selectivity=0.0046, 0.0% returned <k |
| 10k | filter_first (taxon_group=Actinopterygii) | 0.734 | 2.132 | 1.000 | selectivity=0.0106, 0.0% returned <k |
| 10k | vector_first (taxon_group=Actinopterygii) | 70.959 | 97.276 | 1.000 | selectivity=0.0106, 0.0% returned <k |
| 10k | filter_first (taxon_group=Mammalia) | 2.073 | 5.973 | 1.000 | selectivity=0.0332, 0.0% returned <k |
| 10k | vector_first (taxon_group=Mammalia) | 22.467 | 76.637 | 1.000 | selectivity=0.0332, 0.0% returned <k |
| 10k | filter_first (taxon_group=Mollusca) | 3.116 | 8.887 | 1.000 | selectivity=0.0486, 0.0% returned <k |
| 10k | vector_first (taxon_group=Mollusca) | 38.719 | 61.288 | 1.000 | selectivity=0.0486, 0.0% returned <k |
| 10k | filter_first (taxon_group=Insecta) | 15.475 | 18.945 | 1.000 | selectivity=0.1500, 0.0% returned <k |
| 10k | vector_first (taxon_group=Insecta) | 14.617 | 67.377 | 0.995 | selectivity=0.1500, 0.0% returned <k |
| 10k | filter_first (taxon_group=Aves) | 29.746 | 43.522 | 1.000 | selectivity=0.3041, 0.0% returned <k |
| 10k | vector_first (taxon_group=Aves) | 4.491 | 58.909 | 1.000 | selectivity=0.3041, 0.0% returned <k |
| 10k | filter_first (taxon_group=Plantae) | 32.030 | 35.422 | 1.000 | selectivity=0.3392, 0.0% returned <k |
| 10k | vector_first (taxon_group=Plantae) | 14.666 | 56.631 | 0.995 | selectivity=0.3392, 0.0% returned <k |
| 25k | filter_first (taxon_group=Amphibia) | 0.920 | 2.758 | 1.000 | selectivity=0.0053, 0.0% returned <k |
| 25k | vector_first (taxon_group=Amphibia) | 168.619 | 184.590 | 1.000 | selectivity=0.0053, 0.0% returned <k |
| 25k | filter_first (taxon_group=Actinopterygii) | 1.911 | 6.935 | 1.000 | selectivity=0.0119, 0.0% returned <k |
| 25k | vector_first (taxon_group=Actinopterygii) | 99.738 | 182.414 | 1.000 | selectivity=0.0119, 0.0% returned <k |
| 25k | filter_first (taxon_group=Mammalia) | 7.248 | 13.962 | 1.000 | selectivity=0.0332, 0.0% returned <k |
| 25k | vector_first (taxon_group=Mammalia) | 47.048 | 176.556 | 1.000 | selectivity=0.0332, 0.0% returned <k |
| 25k | filter_first (taxon_group=Mollusca) | 12.377 | 15.409 | 1.000 | selectivity=0.0484, 0.0% returned <k |
| 25k | vector_first (taxon_group=Mollusca) | 46.301 | 170.740 | 0.995 | selectivity=0.0484, 0.0% returned <k |
| 25k | filter_first (taxon_group=Insecta) | 46.532 | 77.408 | 1.000 | selectivity=0.1444, 0.0% returned <k |
| 25k | vector_first (taxon_group=Insecta) | 27.303 | 91.713 | 0.958 | selectivity=0.1444, 0.0% returned <k |
| 25k | filter_first (taxon_group=Aves) | 89.315 | 185.966 | 1.000 | selectivity=0.3073, 0.0% returned <k |
| 25k | vector_first (taxon_group=Aves) | 6.071 | 74.112 | 1.000 | selectivity=0.3073, 0.0% returned <k |
| 25k | filter_first (taxon_group=Plantae) | 111.282 | 282.867 | 1.000 | selectivity=0.3382, 0.0% returned <k |
| 25k | vector_first (taxon_group=Plantae) | 45.342 | 96.516 | 0.995 | selectivity=0.3382, 0.0% returned <k |

## Workload 1: indexed vs. full scan (point lookup)

| scale | method | p50 (ms) | p95 (ms) | p50 cold page requests |
|---|---|---|---|---|
| 5k | index | 0.062 | 0.154 | 4.0 |
| 5k | scan | 10.244 | 17.838 | 120.0 |
| 10k | index | 0.073 | 0.161 | 4.0 |
| 10k | scan | 22.233 | 37.702 | 253.0 |
| 25k | index | 0.112 | 0.252 | 4.0 |
| 25k | scan | 47.457 | 95.022 | 529.0 |

## Workload 2: indexed vs. full scan, per taxon_group (structured query)

`FIND IMAGE WHERE taxon_group = <g> AND timestamp >= <t> LIMIT 100`. The same 100 thresholds `t` (quantiles of the 25k pool's observation timestamps at fixed-seed random levels) are reused for every group and at every scale -- only taxon_group (selectivity) and corpus size vary.

| scale | taxon_group | selectivity | method | p50 (ms) | p95 (ms) | p50 cold page requests |
|---|---|---|---|---|---|---|
| 5k | Amphibia | 0.0046 | index | 0.097 | 0.180 | 10.0 |
| 5k | Amphibia | 0.0046 | scan | 30.957 | 31.422 | 335.0 |
| 5k | Actinopterygii | 0.0104 | index | 0.269 | 0.337 | 42.0 |
| 5k | Actinopterygii | 0.0104 | scan | 31.121 | 31.666 | 335.0 |
| 5k | Mammalia | 0.0304 | index | 0.582 | 0.880 | 93.0 |
| 5k | Mammalia | 0.0304 | scan | 31.112 | 31.981 | 335.0 |
| 5k | Mollusca | 0.0484 | index | 0.844 | 1.443 | 136.0 |
| 5k | Mollusca | 0.0484 | scan | 31.009 | 31.408 | 335.0 |
| 5k | Insecta | 0.1476 | index | 2.419 | 4.107 | 416.0 |
| 5k | Insecta | 0.1476 | scan | 31.423 | 31.745 | 335.0 |
| 5k | Aves | 0.3112 | index | 4.763 | 8.748 | 824.0 |
| 5k | Aves | 0.3112 | scan | 31.671 | 33.281 | 335.0 |
| 5k | Plantae | 0.3376 | index | 4.930 | 9.575 | 861.0 |
| 5k | Plantae | 0.3376 | scan | 31.667 | 32.144 | 335.0 |
| 10k | Amphibia | 0.0046 | index | 0.175 | 0.308 | 26.0 |
| 10k | Amphibia | 0.0046 | scan | 53.179 | 54.483 | 555.0 |
| 10k | Actinopterygii | 0.0106 | index | 0.510 | 0.673 | 82.0 |
| 10k | Actinopterygii | 0.0106 | scan | 53.592 | 56.423 | 555.0 |
| 10k | Mammalia | 0.0332 | index | 1.114 | 1.939 | 188.0 |
| 10k | Mammalia | 0.0332 | scan | 53.651 | 54.321 | 555.0 |
| 10k | Mollusca | 0.0486 | index | 1.690 | 2.743 | 284.0 |
| 10k | Mollusca | 0.0486 | scan | 53.618 | 54.084 | 555.0 |
| 10k | Insecta | 0.1500 | index | 4.847 | 8.668 | 841.0 |
| 10k | Insecta | 0.1500 | scan | 54.229 | 55.224 | 555.0 |
| 10k | Aves | 0.3041 | index | 9.506 | 17.550 | 1623.0 |
| 10k | Aves | 0.3041 | scan | 54.769 | 55.612 | 555.0 |
| 10k | Plantae | 0.3392 | index | 10.062 | 20.063 | 1714.0 |
| 10k | Plantae | 0.3392 | scan | 54.976 | 56.331 | 555.0 |
| 25k | Amphibia | 0.0053 | index | 0.461 | 0.840 | 70.0 |
| 25k | Amphibia | 0.0053 | scan | 127.938 | 145.765 | 1219.0 |
| 25k | Actinopterygii | 0.0119 | index | 1.275 | 1.807 | 206.0 |
| 25k | Actinopterygii | 0.0119 | scan | 127.915 | 139.958 | 1219.0 |
| 25k | Mammalia | 0.0332 | index | 2.601 | 4.768 | 447.0 |
| 25k | Mammalia | 0.0332 | scan | 127.692 | 137.196 | 1219.0 |
| 25k | Mollusca | 0.0484 | index | 4.061 | 7.040 | 699.0 |
| 25k | Mollusca | 0.0484 | scan | 126.791 | 129.697 | 1219.0 |
| 25k | Insecta | 0.1444 | index | 14.603 | 25.968 | 2053.0 |
| 25k | Insecta | 0.1444 | scan | 129.529 | 161.430 | 1219.0 |
| 25k | Aves | 0.3073 | index | 29.482 | 62.027 | 4120.0 |
| 25k | Aves | 0.3073 | scan | 129.548 | 137.637 | 1219.0 |
| 25k | Plantae | 0.3382 | index | 30.798 | 99.564 | 4161.0 |
| 25k | Plantae | 0.3382 | scan | 130.142 | 136.257 | 1219.0 |

See `results/workload5_hybrid.png` for the filter-first/vector-first crossover and `results/workload4_recall.png` for ANN recall across scales.

## Observations

**Hybrid crossover bracket (workload 5).** Per scale, ordered by selectivity: the highest-selectivity group where filter-first's p50 is no worse than vector-first's, and the next group, where vector-first wins:
- 5k: filter-first wins through `Insecta` (0.1476), vector-first wins from `Aves` (0.3112) -- crossover bracketed in (0.1476, 0.3112]
- 10k: filter-first wins through `Mollusca` (0.0486), vector-first wins from `Insecta` (0.1500) -- crossover bracketed in (0.0486, 0.1500]
- 25k: filter-first wins through `Mollusca` (0.0484), vector-first wins from `Insecta` (0.1444) -- crossover bracketed in (0.0484, 0.1444]

**Index vs. scan cold page requests (workload 2), per taxon_group:**
- 5k, `Amphibia` (selectivity=0.0046): index 10 pages, scan 335 pages -- index wins
- 5k, `Actinopterygii` (selectivity=0.0104): index 42 pages, scan 335 pages -- index wins
- 5k, `Mammalia` (selectivity=0.0304): index 93 pages, scan 335 pages -- index wins
- 5k, `Mollusca` (selectivity=0.0484): index 136 pages, scan 335 pages -- index wins
- 5k, `Insecta` (selectivity=0.1476): index 416 pages, scan 335 pages -- scan wins
- 5k, `Aves` (selectivity=0.3112): index 824 pages, scan 335 pages -- scan wins
- 5k, `Plantae` (selectivity=0.3376): index 861 pages, scan 335 pages -- scan wins
- 10k, `Amphibia` (selectivity=0.0046): index 26 pages, scan 555 pages -- index wins
- 10k, `Actinopterygii` (selectivity=0.0106): index 82 pages, scan 555 pages -- index wins
- 10k, `Mammalia` (selectivity=0.0332): index 188 pages, scan 555 pages -- index wins
- 10k, `Mollusca` (selectivity=0.0486): index 284 pages, scan 555 pages -- index wins
- 10k, `Insecta` (selectivity=0.1500): index 841 pages, scan 555 pages -- scan wins
- 10k, `Aves` (selectivity=0.3041): index 1623 pages, scan 555 pages -- scan wins
- 10k, `Plantae` (selectivity=0.3392): index 1714 pages, scan 555 pages -- scan wins
- 25k, `Amphibia` (selectivity=0.0053): index 70 pages, scan 1219 pages -- index wins
- 25k, `Actinopterygii` (selectivity=0.0119): index 206 pages, scan 1219 pages -- index wins
- 25k, `Mammalia` (selectivity=0.0332): index 447 pages, scan 1219 pages -- index wins
- 25k, `Mollusca` (selectivity=0.0484): index 699 pages, scan 1219 pages -- index wins
- 25k, `Insecta` (selectivity=0.1444): index 2053 pages, scan 1219 pages -- scan wins
- 25k, `Aves` (selectivity=0.3073): index 4120 pages, scan 1219 pages -- scan wins
- 25k, `Plantae` (selectivity=0.3382): index 4161 pages, scan 1219 pages -- scan wins

**Selectivity below which the index reads fewer pages than the scan (workload 2):**
- 5k: index wins through `Mollusca` (selectivity=0.0484), scan wins from `Insecta` (selectivity=0.1476) -- crossover bracketed in (0.0484, 0.1476]
- 10k: index wins through `Mollusca` (selectivity=0.0486), scan wins from `Insecta` (selectivity=0.1500) -- crossover bracketed in (0.0486, 0.1500]
- 25k: index wins through `Mollusca` (selectivity=0.0484), scan wins from `Insecta` (selectivity=0.1444) -- crossover bracketed in (0.0484, 0.1444]
Index p50 latency was lower than scan's in 21 of 21 (group, scale) cells. LIMIT is never pushed into either plan (`mmdb/query/executor.py:_metadata_candidates` fetches and JSON-deserializes every predicate-matching row before truncating to LIMIT), so cost tracks predicate selectivity x corpus size, not the requested result count. The composite index is not clustered with the heap, so RIDs returned in (media_type, taxon_group, timestamp) order touch heap pages in close to random order. See `results/workload2_page_requests_vs_selectivity.png`.
