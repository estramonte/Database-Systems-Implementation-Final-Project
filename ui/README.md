# mmdb explorer (local, read-only)

A general-purpose, read-only web explorer for the Multimodal Database
Engine. It opens a checkpoint the same way `python -m mmdb --scale <scale>`
does. Every query goes through `mmdb.query.runner.run_query` /
`explain_query`, the same functions the REPL calls. Every number on
screen is either one of the engine's own `QueryResult` fields or a value
read from a real file in `results/` or `data/`.

- **Files:** `server.py` (standard-library HTTP server) and `index.html`
  (the whole page).
- **No dependencies:** standard library only, no build step, no CDN, no
  web fonts, no network calls.
- **Engine access:** a single-threaded server, plus one lock around every
  engine call.
- **Network:** binds to `127.0.0.1` only.
- **Read-only:**
  - `DELETE` (including `EXPLAIN DELETE`) and `.` commands are refused
    before they reach the engine.
  - It has no ingest, rebuild or upload endpoint.
  - It reads no environment variables.
- **Files it serves** (everything else gets a 404, including `..`,
  encoded `%2e%2e` / `%2f`, backslashes and absolute paths):
  - `data/media/**` and `queries/**`
  - top-level `results/*.csv` and `results/*.png`
  - `data/ATTRIBUTION.csv`
  - `data/scales/<scale>/dataset_stats.json`

## Run it (Mac, VS Code, from scratch)

1. Open the project folder in VS Code, then open a terminal
   (**Terminal → New Terminal**). It starts in the repo root.
2. Set up the project environment once:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   The explorer needs nothing beyond this.
3. Make sure the checkpoint exists: `data/scales/25k/` holds `catalog/`,
   `indexes/` and `dataset_stats.json`. If it doesn't, build it once with
   `python scripts/ingest.py --scale 25k`. Don't do this while the
   explorer is running.
4. Start the explorer:
   ```bash
   python ui/server.py                  # 25k checkpoint (default)
   python ui/server.py --scale 10k      # or 5k / 10k
   python ui/server.py --port 8600      # if 8513 is busy
   ```
   Wait for `mmdb viewer: 25k checkpoint, http://127.0.0.1:8513`.
5. Open <http://127.0.0.1:8513> in Chrome or Safari. The open checkpoint
   is shown top right. The first similarity query takes a few seconds
   because CLIP loads (this shows up as embedding time).
6. Press **Ctrl-C** in the terminal to stop. That closes the engine
   cleanly.

## What's on the page

**Query** tab:
- **Query box:** the REPL language (`FIND ... WHERE ... SIMILAR TO ...
  LIMIT k`, `GET <id>`, `EXPLAIN <query>`). Press **Run** or ⌘↵.
  **EXPLAIN only** shows the plan without running anything.
- **Strategy / ANN config:** the same as `.set strategy …` / `.set ann
  A|B`. Loading the page resets them to `auto` / `A`, and the current
  setting is always shown.
- **Compare strategies:** runs the query under each applicable plan, back
  to back, then restores `auto` and your ANN config:

  | Query type | Plans compared |
  |---|---|
  | hybrid | filter_first vs. vector_first |
  | similarity only | exact vs. ANN A vs. ANN B |
  | metadata only | index vs. scan |
  | GET | index vs. scan |

  It shows latency, candidates, pages, whether the rows match, and the
  speed-up factor.
- **Query builder and Query inputs:** the builder fills the query box from
  form fields. The inputs drawer is a gallery of the held-out files in
  `queries/` for choosing a SIMILAR TO target.
- **Results:** every query gets an instrumentation strip with plain-English
  lines. Results show as cards, with the query photo or sound and a map
  of result locations. Click **Details** for all metadata plus the credit
  from `data/ATTRIBUTION.csv`.
- **History:** this session's queries. Click one to run it again.

**Other tabs:**
- **Dataset:** counts and taxon groups from
  `data/scales/<scale>/dataset_stats.json`. Storage sizes come from that
  scale's row in `results/dataset_stats.csv`, because the JSON doesn't
  record them.
- **Benchmarks:** the tables and figures from `scripts/benchmark.py`
  (`results/workload*.csv` / `.png`), labeled as offline benchmark results.
- **Guide:** how to read the numbers.

**Deep links** (handy for recording): `#q=<url-encoded query>` runs a
query on load, `#compare=<query>` runs a comparison,
`#tab=dataset|bench|guide` opens a tab, `#detail=1` opens the first
result, and `#open=builderDrawer,pickerDrawer` expands the drawers.

Page requests and physical reads depend on what is already in the buffer
pool, just as in the REPL. Start fresh and run queries in the same order
to reproduce the numbers in `DEMO.md`. Rows and candidate counts do not
depend on order.
