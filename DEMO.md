# Demo script (about 10 minutes)

A live walkthrough of the engine on the 25k checkpoint: 25,000
iNaturalist photos and 2,267 Xeno-canto recordings from Southern
California. Every query input comes from `queries/`, which holds 20
photos and 10 recordings that were held out and never ingested.

The outputs below were recorded from a run of exactly these commands on
a copy of `data/scales/25k`. Each row's `size=` field is trimmed. Your
latencies will differ, especially the first query's embedding time, which
includes loading CLIP. Plans, rows, candidate counts and page counts are
deterministic.

**Before the demo:** `data/scales/25k` must exist (`python
scripts/ingest.py --scale 25k`). Section 8 deletes object 513, so rebuild
the checkpoint afterwards, or run the demo on a copy:

```bash
cp -R data/scales/25k /tmp/demo25k
python -c "from mmdb.engine import Engine; from mmdb.__main__ import run_repl; \
e = Engine(catalog_dir='/tmp/demo25k/catalog', index_dir='/tmp/demo25k/indexes'); run_repl(e); e.close()"
```

Or run `python -m mmdb --scale 25k` against the real checkpoint and
rebuild after.

---

## 1. The data and a point lookup (1 min)

> Talking point: every object is a real observation. Images carry
> iNaturalist's iconic taxon, species, coordinates and observation time;
> audio adds quality, call type and duration. All of it sits in a box from
> Santa Barbara to San Diego.

```
db> GET 513
plan: index  (object_id point lookup via the unique B+ tree)
  #513  image  image/inat_227119457.jpg  timestamp=1720104716, taxon_group=Plantae, species=California primrose, lat=32.8368, lng=-117.04587, width=180, height=240
latency: 0.193 ms  candidates examined: 1  page requests: 4 (4 physical reads)
```

> Four pages: the tree header, root, leaf and one heap page.

## 2. Structured query: index vs. scan (1.5 min)

```
db> FIND IMAGE WHERE taxon_group = 'Amphibia' AND timestamp >= '2024-01-01' LIMIT 5
plan: index  (WHERE taxon_group = '...' is covered by the (media_type, taxon_group, timestamp) B+ tree)
  #811  image  image/inat_340089222.jpg  timestamp=1771350992, taxon_group=Amphibia, species=Pacific chorus frog, lat=33.2337, lng=-117.25361, ...
  #2484  image  image/inat_393258695.jpg  timestamp=1746831152, taxon_group=Amphibia, species=Black-bellied Slender Salamander, ...
  #3168  image  image/inat_385572084.jpg  ... species=Black-bellied Slender Salamander, ...
  #4113  image  image/inat_335629616.jpg  ... species=Western Toad, ...
  #4861  image  image/inat_325232868.jpg  ... species=Western Toad, ...
latency: 1.812 ms  candidates examined: 52  page requests: 56 (19 physical reads)
db> .set strategy scan
db> FIND IMAGE WHERE taxon_group = 'Amphibia' AND timestamp >= '2024-01-01' LIMIT 5
plan: scan  (forced by '.set strategy scan')
  (same 5 rows)
latency: 131.633 ms  candidates examined: 25000  page requests: 1219 (1185 physical reads)
db> .set strategy auto
```

> Same answer, but 56 pages against 1,219. Amphibia is 0.5% of the
> images. For big groups the picture flips: at 25k the index reads more
> pages than the scan from Insecta (~14%) up
> (`results/workload2_page_requests_vs_selectivity.png`).

## 3. The media-type prefix in the index key (1 min)

```
db> FIND AUDIO WHERE taxon_group = 'Amphibia' LIMIT 3
plan: index  (WHERE taxon_group = '...' is covered by the (media_type, taxon_group, timestamp) B+ tree)
  #26824  audio  audio/XC982077.wav  timestamp=1484003880, taxon_group=Amphibia, species=Pacific Treefrog, lat=32.6442, lng=-117.0199, quality=A, call_type=advertisement call, duration=51.49
  #26858  audio  audio/XC1099440.wav  ... species=California Red-legged Frog, ... duration=3.0
  #26859  audio  audio/XC1099448.wav  ... species=California Red-legged Frog, ... duration=3.0
latency: 2.478 ms  candidates examined: 395  page requests: 403 (8 physical reads)
```

> 395 candidates, exactly the number of Amphibia recordings. None of the
> 133 Amphibia images were read. Images and audio share `taxon_group`, so
> the key starts with a 1-byte media type, and each `FIND` scans only its
> own type's range. Before that change, the image query read 418 entries
> to return 23 images at 5k (`DECISIONS.md`). LIMIT is applied after the
> fetch, which is why all 395 are examined.

## 4. Similarity search: ANN and its two configurations (1.5 min)

A Gray Buckeye butterfly (`queries/image/inat_409367882.jpg`):

```
db> FIND IMAGE SIMILAR TO 'queries/image/inat_409367882.jpg' LIMIT 5
plan: ann  (SIMILAR TO with no predicate: ANN (config A) is the default for speed (use '.set strategy exact' for the exhaustive baseline))
  #18700  image  image/inat_349065477.jpg  similarity=0.9174  ... taxon_group=Insecta, species=Gray Buckeye, ...
  #6430  image  image/inat_388958201.jpg  similarity=0.9108  ... taxon_group=Insecta, species=Gray Buckeye, ...
  #8174  image  image/inat_304109965.jpg  similarity=0.9004  ... taxon_group=Insecta, species=Painted Lady, ...
  #17386  image  image/inat_337737276.jpg  similarity=0.8988  ... taxon_group=Insecta, species=Painted Lady, ...
  #22720  image  image/inat_361586278.jpg  similarity=0.8976  ... taxon_group=Insecta, species=California Tortoiseshell, ...
latency: 1.682 ms  embedding: 53.728 ms  candidates examined: 32  page requests: 5 (2 physical reads)
db> .set ann B
db> FIND IMAGE SIMILAR TO 'queries/image/inat_409367882.jpg' LIMIT 5
plan: ann  (... ANN (config B) ...)
  (same 5 rows)
latency: 4.256 ms  embedding: 43.638 ms  candidates examined: 128  page requests: 5 (0 physical reads)
db> .set ann A
```

> Two other Gray Buckeyes, then other butterflies. Config B examines 128
> candidates (ef_search=128) against A's 32. Over the benchmark, A's
> recall@10 is 0.989 at 25k and B's is 1.000, at about twice A's latency
> (`results/workload4_ann_vs_exact.csv`).

Optionally, a Wavy Turban sea snail (`queries/image/inat_399914597.jpg`),
an honest mixed result: three molluscs (Wavy Turban, Kellet's Whelk,
Norris's Topsnail), plus a sea cucumber and a gooseneck barnacle, all
tide-pool animals.

## 5. Hybrid queries and EXPLAIN (3 min)

**Selective predicate, so filter-first.** A Gopher Snake photo
(`queries/image/inat_238116293.jpg`), restricted to reptiles:

```
db> EXPLAIN FIND IMAGE WHERE taxon_group = 'Reptilia' SIMILAR TO 'queries/image/inat_238116293.jpg' LIMIT 5
plan: filter_first  (estimated selectivity 0.0372 <= threshold 0.0800: filter first, then exact similarity on the (small) survivor set)
db> FIND IMAGE WHERE taxon_group = 'Reptilia' SIMILAR TO 'queries/image/inat_238116293.jpg' LIMIT 5
plan: filter_first  (estimated selectivity 0.0372 <= threshold 0.0800: ...)
  #3208  image  image/inat_397218064.jpg  similarity=0.8820  ... species=California King Snake, ...
  #19332  image  image/inat_411418625.jpg  similarity=0.8726  ... species=Southern Pacific Rattlesnake, ...
  #12159  image  image/inat_404340572.jpg  similarity=0.8713  ... species=Western Fence Lizard, ...
  #4421  image  image/inat_356318546.jpg  similarity=0.8608  ... species=Southern Alligator Lizard, ...
  #8450  image  image/inat_397354958.jpg  similarity=0.8592  ... species=Western Fence Lizard, ...
latency: 89.716 ms  embedding: 49.719 ms  candidates examined: 931  page requests: 950 (389 physical reads)
```

> `EXPLAIN` prints the plan and the estimate without running the query.
> Forcing `.set strategy vector_first` here returns the same five rows,
> examining 10 candidates (9.9 ms in this run). Reptilia at 3.7% is near
> the low end of the bracket, and this photo is snake-like enough that ANN
> finds reptiles immediately. In the benchmark, at similar selectivities
> (Mammalia 3.3%, Mollusca 4.8%), filter-first wins on p50 over the 20
> query photos, because most of them don't resemble the group and
> vector-first has to dig. The point to make: the threshold is
> a bracket, not an oracle (`DECISIONS.md`).

**Unselective predicate, so vector-first.** A Mallard
(`queries/image/inat_286951647.jpg`), restricted to birds, which are 31%
of the images:

```
db> FIND IMAGE WHERE taxon_group = 'Aves' SIMILAR TO 'queries/image/inat_286951647.jpg' LIMIT 5
plan: vector_first  (estimated selectivity 0.3073 > threshold 0.0800: ANN first, then filter with overfetch)
  #5692  image  image/inat_285666421.jpg  similarity=0.8805  ... species=Wood Duck, ...
  #10115  image  image/inat_360105554.jpg  similarity=0.8799  ... species=Mallard, ...
  #9973  image  image/inat_248771650.jpg  similarity=0.8778  ... species=Mallard, ...
  #17756  image  image/inat_395949532.jpg  similarity=0.8760  ... species=Cinnamon Teal, ...
  #1423  image  image/inat_142716997.jpg  similarity=0.8741  ... species=American Coot, ...
latency: 2.373 ms  embedding: 137.528 ms  candidates examined: 10  page requests: 10 (6 physical reads)
db> .set strategy filter_first
db> FIND IMAGE WHERE taxon_group = 'Aves' SIMILAR TO 'queries/image/inat_286951647.jpg' LIMIT 5
plan: filter_first  (forced by '.set strategy filter_first')
  (same 5 rows)
latency: 323.072 ms  embedding: 60.315 ms  candidates examined: 7683  page requests: 7778 (2450 physical reads)
db> .set strategy auto
```

> Ducks and a coot, all waterbirds. Filter-first materializes all 7,683
> birds to produce the same answer.

**Orange County box (lat 33.4 to 33.95, lng -118.12 to -117.41).** A
Western Fence Lizard photographed in Orange County
(`queries/image/inat_405118834.jpg`):

```
db> EXPLAIN FIND IMAGE WHERE lat >= 33.4 AND lat <= 33.95 AND lng >= -118.12 AND lng <= -117.41 SIMILAR TO 'queries/image/inat_405118834.jpg' LIMIT 5
plan: vector_first  (estimated selectivity 1.0000 > threshold 0.0800: ANN first, then filter with overfetch)
db> FIND IMAGE WHERE lat >= 33.4 AND lat <= 33.95 AND lng >= -118.12 AND lng <= -117.41 SIMILAR TO 'queries/image/inat_405118834.jpg' LIMIT 5
plan: vector_first  (estimated selectivity 1.0000 > threshold 0.0800: ANN first, then filter with overfetch)
  #20644  image  image/inat_70231144.jpg  similarity=0.9060  ... taxon_group=Insecta, species=Gray Bird Grasshopper, lat=33.55005, lng=-117.72912, ...
  #3849  image  image/inat_286436770.jpg  similarity=0.8788  ... taxon_group=Aves, species=Black Phoebe, lat=33.70371, lng=-118.00472, ...
  #15087  image  image/inat_359353034.jpg  similarity=0.8679  ... taxon_group=Reptilia, species=Western Fence Lizard, lat=33.70494, lng=-118.00106, ...
  #9293  image  image/inat_279293005.jpg  similarity=0.8675  ... taxon_group=Insecta, species=Formica perpilosa, lat=33.74542, lng=-118.06988, ...
  #8463  image  image/inat_347396601.jpg  similarity=0.8674  ... taxon_group=Aves, species=Downy Woodpecker, lat=33.75322, lng=-118.09114, ...
latency: 6.321 ms  embedding: 101.670 ms  candidates examined: 80  page requests: 150 (22 physical reads)
```

> The estimate is 1.0 because range predicates have no per-value counts
> and do not narrow it. That is a documented limitation. Here vector-first
> is still the right call: the box holds 5,749 of the 25,000 images (23%).
> Forced filter-first returns the same rows in 153.9 ms after examining
> 5,749 candidates. Notice the results: CLIP is matching the *photo*
> (a small brown animal on dry ground), so a grasshopper ranks above the
> lizard.

Adding a `taxon_group` predicate gives the planner an estimate to work
with:

```
db> FIND IMAGE WHERE taxon_group = 'Reptilia' AND lat >= 33.4 AND lat <= 33.95 AND lng >= -118.12 AND lng <= -117.41 SIMILAR TO 'queries/image/inat_405118834.jpg' LIMIT 5
plan: filter_first  (estimated selectivity 0.0372 <= threshold 0.0800: filter first, then exact similarity on the (small) survivor set)
  #15087  image  image/inat_359353034.jpg  similarity=0.8679  ... species=Western Fence Lizard, lat=33.70494, lng=-118.00106, ...
  #6197  image  image/inat_25893983.jpg  similarity=0.8646  ... species=California Striped Racer, lat=33.83821, lng=-117.75623, ...
  #17640  image  image/inat_405276912.jpg  similarity=0.8628  ... species=Western Fence Lizard, lat=33.88787, lng=-117.88306, ...
  #13204  image  image/inat_404804046.jpg  similarity=0.8559  ... species=Sonoran Spotted Whiptail, lat=33.66042, lng=-117.84348, ...
  #2722  image  image/inat_335308655.jpg  similarity=0.8551  ... species=Western Fence Lizard, lat=33.80966, lng=-118.08697, ...
latency: 8.570 ms  embedding: 174.145 ms  candidates examined: 164  page requests: 950 (396 physical reads)
```

> Five Orange County reptiles, three of them Western Fence Lizards. The
> index fetches all 931 reptiles (950 pages), and 164 of them pass the box
> and get an exact similarity score.

## 6. Audio similarity (1.5 min)

A Flammulated Owl call (`queries/audio/XC483519.mp3`, held out):

```
db> FIND AUDIO SIMILAR TO 'queries/audio/XC483519.mp3' LIMIT 5
plan: ann  (SIMILAR TO with no predicate: ANN (config A) is the default for speed (use '.set strategy exact' for the exhaustive baseline))
  #26357  audio  audio/XC548134.mp3  similarity=0.9720  ... species=Great Horned Owl, ... call_type=begging call, song, ...
  #26481  audio  audio/XC604988.mp3  similarity=0.9702  ... species=Western Screech Owl, ... call_type=song, duration=50.01
  #26354  audio  audio/XC545009.mp3  similarity=0.9694  ... species=Great Horned Owl, ... call_type=song, duration=56.74
  #26290  audio  audio/XC492814.mp3  similarity=0.9602  ... species=Lesser Goldfinch, ... call_type=song, duration=31.83
  #26318  audio  audio/XC519400.mp3  similarity=0.9557  ... species=Great Horned Owl, ... call_type=song, duration=49.97
latency: 0.553 ms  embedding: 1224.220 ms  candidates examined: 32  page requests: 5 (0 physical reads)
db> .set strategy exact
db> FIND AUDIO SIMILAR TO 'queries/audio/XC483519.mp3' LIMIT 5
plan: exact  (forced by '.set strategy exact')
  (same 5 rows)
latency: 15.779 ms  embedding: 67.867 ms  candidates examined: 2267  page requests: 5 (0 physical reads)
db> .set strategy auto
```

> Four of the five are owls (Great Horned x3, Western Screech), checked
> against the Xeno-canto species labels, not by ear. MFCCs capture
> low-pitched, hooting calls well. ANN matches the exact search here.
> Point out the scores: audio similarities are compressed near 1.0
> because the raw MFCC vectors share a large common offset (`DECISIONS.md`,
> audio embedding check). Compare them within one result list, never
> against image scores.

## 7. Error handling (0.5 min)

```
db> FIND VIDEO WHERE duration < 60 SIMILAR TO 'example.mp4' LIMIT 20
error: FIND VIDEO is not supported: this system indexes images and audio only
db> FIND IMAGE WHERE taxon_group ~ 'Aves'
error: unexpected character '~' at position 29
```

## 8. Delete (0.5 min)

```
db> DELETE 513
plan: delete  (index lookup, then tombstone in heap/B+trees/ANN)
  #513  deleted=True
latency: 0.995 ms  candidates examined: 1  page requests: 12 (5 physical reads)
db> GET 513
plan: index  (object_id point lookup via the unique B+ tree)
  (no results)
latency: 0.115 ms  candidates examined: 0  page requests: 3 (0 physical reads)
db> FIND IMAGE SIMILAR TO #513 LIMIT 3
error: object 513 not found (or deleted)
```

> A one-byte tombstone in the heap, removal from both B+ trees, and
> `mark_deleted` in the ANN indexes.

## 9. Close on the measurements (1 min)

Open `results/summary.md` and `results/workload5_hybrid.png`:

- Filter-first wins through Mollusca (~4.8%) and vector-first wins from
  Insecta (~14.4%) at 10k and 25k. The planner's 0.08 threshold is a point
  inside that bracket, not a measured crossover.
- At 5k the crossover sits higher, so one global threshold is a
  simplification that favors the larger checkpoints.
