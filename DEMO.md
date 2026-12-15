# Demo script (8-12 minutes)

Run everything from the project root with `.venv` activated. Commands
assume `python scripts/benchmark.py` has already been run at least once
(so `results/` and a populated `data/` exist); if not, `python -m mmdb`
still works against whatever's been ingested so far via
`python scripts/ingest.py --target 25000`.

## 1. Data ingestion / already-populated catalog (~1.5 min)

Say: "The catalog is a heap file of 4KB slotted pages I wrote from
scratch; media payloads stay as files on disk, the catalog stores a path
and size."

```bash
ls data/media/image | wc -l
ls data/media/audio | wc -l
python -c "
from mmdb.engine import Engine
e = Engine()
print('total objects:', e.catalog.count())
print('by media type:', dict(e.catalog.value_counts['media_type']))
print('by camera:', dict(e.catalog.value_counts['camera']))
e.close()
"
```

Point out: `is_synthetic` objects share a parent's payload and only add a
new (noised) embedding row -- show one with:

```bash
python -m mmdb
db> GET <a synthetic object_id from the printout above>
```

## 2. Point lookup (~1 min)

```
db> GET 513
db> .set strategy scan
db> GET 513
db> .set strategy index
```

Say: "Same answer either way; the index plan does O(log n) page
requests, the scan plan touches every live row -- the printed `page
requests` number after each query shows the difference directly, and
`results/workload1_point_lookup.csv` has it averaged over 100+ queries
per scale checkpoint."

## 3. Structured metadata query (~1.5 min)

```
db> FIND IMAGE WHERE camera = 'drone' LIMIT 10
db> EXPLAIN FIND IMAGE WHERE camera = 'drone' AND timestamp >= '2026-01-01' LIMIT 10
```

Say: "`camera` and `timestamp` are a composite B+ tree key; the planner
picks the index automatically because there's a `camera =` equality
predicate."

## 4. Exact similarity search (~1.5 min)

```
db> .set strategy exact
db> FIND IMAGE SIMILAR TO 'query.jpg' LIMIT 10
```

Say: "This is the ground truth: brute-force cosine similarity -- a dot
product, since every embedding is L2-normalized at ingest -- over every
live vector."

## 5. ANN similarity search (~1.5 min)

```
db> .set strategy ann
db> .set ann A
db> FIND IMAGE SIMILAR TO 'query.jpg' LIMIT 10
db> .set ann B
db> FIND IMAGE SIMILAR TO 'query.jpg' LIMIT 10
```

Say: "Config B (higher M, higher ef_construction/ef_search) should cost
more candidates examined and more latency for higher recall -- see
`results/workload4_ann_vs_exact.csv` / `results/workload4_recall.png`
for Recall@10 against the exact baseline across all four scales."

## 6. Hybrid metadata/vector query (~1.5 min)

```
db> .set strategy filter_first
db> FIND IMAGE WHERE camera = 'drone' SIMILAR TO 'query.jpg' LIMIT 10
db> .set strategy vector_first
db> FIND IMAGE WHERE camera = 'drone' SIMILAR TO 'query.jpg' LIMIT 10
db> .set strategy auto
db> EXPLAIN FIND IMAGE WHERE camera = 'drone' SIMILAR TO 'query.jpg' LIMIT 10
db> EXPLAIN FIND IMAGE WHERE camera = 'spycam' SIMILAR TO 'query.jpg' LIMIT 10
```

Say: "`drone` is ~10% selective, `spycam` is ~0.1%; the planner's EXPLAIN
reason line shows the estimated selectivity it computed and which side of
the threshold it fell on. The threshold itself came from
`results/workload5_hybrid.csv` / `results/workload5_hybrid.png` -- not a
guess."

## 7. Comparison between two execution strategies (~1 min)

Point back at the printed `latency` numbers from step 6's two manual
runs, or at `results/workload5_hybrid.csv` filtered to one scale/camera,
to show filter-first winning at low selectivity and vector-first winning
at high selectivity.

## 8. Performance output / instrumentation (~1 min)

```bash
cat results/summary.md
```

Say: "Every number on this page came from `scripts/benchmark.py` writing
to `results/` -- nothing here is hand-typed. Page counts were measured
with a cold buffer pool (`BufferPool.clear()` before each query);
latency was measured warm."

## Wrap-up (~0.5 min)

One important implementation choice to call out live: whole-object audio
indexing (no sub-clip windowing) and why -- see the "Whole-object vs.
windowed audio indexing" entry in `DECISIONS.md`.
