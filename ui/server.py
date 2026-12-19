"""Local, read-only web explorer for the mmdb engine.

    python ui/server.py                 # opens data/scales/25k, serves http://127.0.0.1:8513
    python ui/server.py --scale 10k --port 8600

It opens the checkpoint exactly the way `python -m mmdb --scale <scale>`
does, and runs every query through mmdb.query.runner.run_query /
explain_query, the same functions the REPL calls. Strategy and ANN changes
go through Engine.set_strategy / Engine.set_ann_config, validated against
the same sets the REPL's `.set` uses. DELETE is refused before it reaches
the engine. Nothing here writes a file.

Standard library only on top of the project's own code. Single-threaded
server (http.server.HTTPServer) and every engine call is additionally
wrapped in one lock. Binds to 127.0.0.1 only. Reads no environment variables.
"""

import argparse
import csv
import json
import mimetypes
import os
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

UI_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(UI_DIR)
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # relative SIMILAR TO paths resolve as they do for `python -m mmdb` run from the repo root

from mmdb.config import DATA_DIR, MEDIA_DIR, SCALES, SCALES_DIR  # noqa: E402
from mmdb.engine import VALID_STRATEGIES, Engine  # noqa: E402
from mmdb.query.ast import DeleteQuery, FindQuery, GetQuery, SimilarToFile, SimilarToObject  # noqa: E402
from mmdb.query.errors import QueryError  # noqa: E402
from mmdb.query.parser import parse_query  # noqa: E402
from mmdb.query.runner import explain_query, run_query  # noqa: E402
from mmdb.vectorsearch.ann import CONFIGS  # noqa: E402

QUERIES_DIR = os.path.realpath(os.path.join(ROOT, "queries"))
RESULTS_DIR = os.path.realpath(os.path.join(ROOT, "results"))
MEDIA_ROOT = os.path.realpath(MEDIA_DIR)
ATTRIBUTION_CSV = os.path.realpath(os.path.join(DATA_DIR, "ATTRIBUTION.csv"))
INDEX_HTML = os.path.join(UI_DIR, "index.html")
QUERY_EXTS = {"image": (".jpg", ".jpeg", ".png"), "audio": (".mp3", ".wav", ".ogg", ".flac")}

ENGINE: Engine | None = None
SCALE = "25k"
STATS: dict = {}
CREDITS: dict = {}  # "data/media/image/x.jpg" or "queries/image/x.jpg" -> attribution row
LOCK = threading.Lock()


# --------------------------------------------------------------------------- read-only file access
def _clean_parts(rel: str) -> list[str] | None:
    """Split a URL-decoded relative path; None on anything suspicious."""
    if not rel or rel[0] in "/\\" or "\\" in rel or "\x00" in rel or os.path.isabs(rel) or ":" in rel:
        return None
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return parts


def _inside(full: str, base: str) -> bool:
    return os.path.commonpath([full, base]) == base


def resolve_served(url_path: str) -> str | None:
    """Map a URL path to a file it is allowed to serve, or None.

    Allowed: /media/** (data/media), /queries/** (queries), /results/<file>.csv|.png
    (top level of results/ only), /data/ATTRIBUTION.csv, /data/scales/<scale>/dataset_stats.json.
    """
    rel = urllib.parse.unquote(url_path.lstrip("/"))
    parts = _clean_parts(rel)
    if parts is None:
        return None
    head, rest = parts[0], parts[1:]
    full = None
    if head == "media" and rest:
        full, base = os.path.realpath(os.path.join(MEDIA_ROOT, *rest)), MEDIA_ROOT
    elif head == "queries" and rest:
        full, base = os.path.realpath(os.path.join(QUERIES_DIR, *rest)), QUERIES_DIR
    elif head == "results" and len(rest) == 1 and rest[0].lower().endswith((".csv", ".png")):
        full, base = os.path.realpath(os.path.join(RESULTS_DIR, rest[0])), RESULTS_DIR
    elif rest == ["ATTRIBUTION.csv"] and head == "data":
        full, base = ATTRIBUTION_CSV, os.path.dirname(ATTRIBUTION_CSV)
    elif head == "data" and len(rest) == 3 and rest[0] == "scales" and rest[1] in SCALES and rest[2] == "dataset_stats.json":
        base = os.path.realpath(os.path.join(SCALES_DIR, rest[1]))
        full = os.path.realpath(os.path.join(base, "dataset_stats.json"))
    if full is None or not _inside(full, base) or not os.path.isfile(full):
        return None
    return full


def url_for_file(path: str) -> str | None:
    """Map a filesystem path (absolute or relative to ROOT) to a /media or /queries URL, if servable."""
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(ROOT, path))
    for prefix, base in (("media", MEDIA_ROOT), ("queries", QUERIES_DIR)):
        if _inside(full, base) and os.path.isfile(full):
            return f"/{prefix}/" + urllib.parse.quote(os.path.relpath(full, base).replace(os.sep, "/"))
    return None


def credit_for(path: str) -> dict | None:
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(ROOT, path))
    key = os.path.relpath(full, ROOT).replace(os.sep, "/")
    return CREDITS.get(key)


def load_credits() -> dict:
    out = {}
    if os.path.isfile(ATTRIBUTION_CSV):
        with open(ATTRIBUTION_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["media_id"]] = {k: row.get(k, "") for k in ("source", "source_id", "creator", "license", "url")}
    return out


def read_csv(name: str) -> list[dict]:
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- JSON shaping
def to_jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    try:
        return v.item()  # numpy scalars
    except AttributeError:
        return str(v)


def row_to_json(row: dict) -> dict:
    out = {k: to_jsonable(v) for k, v in row.items()}
    loc = row.get("physical_location")
    if loc:
        p = os.path.join(MEDIA_DIR, loc)
        out["media_url"] = url_for_file(p)
        out["credit"] = credit_for(p)
    return out


def result_to_json(result) -> dict:
    # Every number here is a field of the engine's own QueryResult; nothing is computed.
    return {
        "plan_name": result.plan_name, "plan_reason": result.plan_reason,
        "rows": [row_to_json(r) for r in result.rows],
        "latency_ms": result.latency_ms, "embedding_ms": result.embedding_ms,
        "candidates_examined": result.candidates_examined,
        "page_requests": result.page_requests, "physical_reads": result.physical_reads,
    }


def describe(parsed) -> dict:
    """Shape of the query, from the AST only (no engine call, so instrumentation is untouched)."""
    if isinstance(parsed, GetQuery):
        return {"kind": "get", "object_id": parsed.object_id}
    target = None
    if isinstance(parsed.similar_to, SimilarToFile):
        p = parsed.similar_to.path
        target = {"kind": "file", "path": p, "url": url_for_file(p), "credit": credit_for(p)}
    elif isinstance(parsed.similar_to, SimilarToObject):
        target = {"kind": "object", "object_id": parsed.similar_to.object_id}
    return {"kind": "find", "media_type": parsed.media_type, "has_pred": bool(parsed.predicates),
            "has_sim": parsed.similar_to is not None, "limit": parsed.limit, "target": target}


def state() -> dict:
    return {"strategy": ENGINE.strategy, "ann": ENGINE.active_ann_config, "scale": SCALE,
            "strategies": sorted(VALID_STRATEGIES), "ann_configs": sorted(CONFIGS),
            "totals": {"image": STATS.get("image_count"), "audio": STATS.get("audio_count"),
                       "objects": STATS.get("total_objects")}}


def split_explain(text: str) -> tuple[bool, str]:
    # Same rule as mmdb.__main__.run_repl
    if text[:8].upper() == "EXPLAIN ":
        return True, text[8:].strip()
    return False, text


def parse_read_only(text: str):
    """Parse, refusing anything that would write. Raises QueryError."""
    if text.startswith("."):
        raise QueryError("dot commands are not accepted here; use the Strategy / ANN config controls")
    parsed = parse_query(text)
    if isinstance(parsed, DeleteQuery):
        raise QueryError("DELETE is disabled in this read-only viewer")
    if not isinstance(parsed, (FindQuery, GetQuery)):
        raise QueryError("only FIND, GET and EXPLAIN are accepted")
    return parsed


# --------------------------------------------------------------------------- API
def api_query(body: dict) -> dict:
    text = str(body.get("q", "")).strip()
    if not text:
        return {"error": "empty query", "state": state()}
    explain, inner = split_explain(text)
    explain = explain or bool(body.get("explain"))
    with LOCK:
        try:
            parsed = parse_read_only(inner)
            info = describe(parsed)
            if explain:
                plan = explain_query(inner, ENGINE)
                return {"explain": True, "plan_name": plan.name, "plan_reason": plan.reason,
                        "info": info, "state": state()}
            res = run_query(inner, ENGINE)
            return {"explain": False, "result": result_to_json(res), "info": info, "state": state()}
        except QueryError as exc:
            return {"error": str(exc), "state": state()}


def api_set(body: dict) -> dict:
    with LOCK:
        if "strategy" in body:
            s = body["strategy"]
            if s not in VALID_STRATEGIES:
                return {"error": f"unknown strategy {s!r}; choose from {sorted(VALID_STRATEGIES)}", "state": state()}
            ENGINE.set_strategy(s)
        if "ann" in body:
            a = body["ann"]
            if a not in CONFIGS:
                return {"error": f"unknown ANN config {a!r}; choose from {sorted(CONFIGS)}", "state": state()}
            ENGINE.set_ann_config(a)
        return {"state": state()}


def compare_plan(parsed) -> tuple[str, list[tuple[str, str, str | None]]]:
    """(mode, [(label, strategy, ann_config_or_None)]) for a parsed query."""
    if isinstance(parsed, GetQuery):
        return "point lookup", [("index", "index", None), ("scan", "scan", None)]
    if parsed.predicates and parsed.similar_to is not None:
        return "hybrid", [("filter_first", "filter_first", None), ("vector_first", "vector_first", None)]
    if parsed.similar_to is not None:
        return "similarity", [("exact", "exact", None), ("ANN A", "ann", "A"), ("ANN B", "ann", "B")]
    return "metadata", [("index", "index", None), ("scan", "scan", None)]


def api_compare(body: dict) -> dict:
    text = str(body.get("q", "")).strip()
    _, inner = split_explain(text)
    with LOCK:
        try:
            parsed = parse_read_only(inner)
        except QueryError as exc:
            return {"error": str(exc), "state": state()}
        mode, runs = compare_plan(parsed)
        prior_ann = ENGINE.active_ann_config
        out = {"mode": mode, "info": describe(parsed), "runs": []}
        try:
            for label, strat, ann in runs:
                ENGINE.set_strategy(strat)
                if ann:
                    ENGINE.set_ann_config(ann)
                try:
                    out["runs"].append({"label": label, "strategy": strat, "ann": ann,
                                        "result": result_to_json(run_query(inner, ENGINE))})
                except QueryError as exc:
                    out["runs"].append({"label": label, "strategy": strat, "ann": ann, "error": str(exc)})
        finally:
            ENGINE.set_strategy("auto")
            ENGINE.set_ann_config(prior_ann)
        out["state"] = state()
        return out


def api_queries() -> dict:
    out = {}
    for mt, exts in QUERY_EXTS.items():
        d = os.path.join(QUERIES_DIR, mt)
        names = sorted(n for n in os.listdir(d) if n.lower().endswith(exts)) if os.path.isdir(d) else []
        out[mt] = [{"path": f"queries/{mt}/{n}", "url": f"/queries/{mt}/{urllib.parse.quote(n)}",
                    "credit": CREDITS.get(f"queries/{mt}/{n}")} for n in names]
    return out


def api_stats() -> dict:
    storage = next((r for r in read_csv("dataset_stats.csv") if r.get("scale_label") == SCALE), None)
    return {"scale": SCALE, "stats": STATS, "storage": storage,
            "stats_file": f"data/scales/{SCALE}/dataset_stats.json"}


def api_benchmarks() -> dict:
    files = {"point_lookup": "workload1_point_lookup.csv", "structured": "workload2_structured_query.csv",
             "exact": "workload3_exact_similarity.csv", "ann": "workload4_ann_vs_exact.csv",
             "hybrid": "workload5_hybrid.csv"}
    pngs = [n for n in ("workload5_hybrid.png", "workload2_page_requests_vs_selectivity.png",
                        "workload1_latency.png", "workload4_recall.png")
            if os.path.isfile(os.path.join(RESULTS_DIR, n))]
    return {"scale": SCALE, "tables": {k: read_csv(v) for k, v in files.items()},
            "files": files, "images": [{"name": n, "url": f"/results/{n}"} for n in pngs]}


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "mmdb-viewer"

    def log_message(self, fmt, *args):
        sys.stderr.write("[ui] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        no_store = ctype.startswith(("application/json", "text/html"))
        self.send_header("Cache-Control", "no-store" if no_store else "max-age=3600")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(INDEX_HTML, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        api = {"/api/state": lambda: state(), "/api/queries": api_queries,
               "/api/stats": api_stats, "/api/benchmarks": api_benchmarks}
        if path in api:
            with LOCK:
                return self._json(api[path]())
        full = resolve_served(path)
        if full is None:
            return self._send(404, b"not found", "text/plain")
        self._serve_file(full)

    def _serve_file(self, full: str):
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype == "audio/x-wav":
            ctype = "audio/wav"
        if ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        size = os.path.getsize(full)
        rng = self.headers.get("Range", "")
        with open(full, "rb") as f:  # read-only
            if rng.startswith("bytes="):  # Safari needs byte ranges to play audio
                try:
                    a, _, b = rng[6:].split(",")[0].partition("-")
                    start = int(a) if a else max(0, size - int(b))
                    end = min(int(b) if (a and b) else size - 1, size - 1)
                    if start > end or start >= size:
                        raise ValueError
                except ValueError:
                    return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
                f.seek(start)
                return self._send(206, f.read(end - start + 1), ctype,
                                  {"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})
            return self._send(200, f.read(), ctype, {"Accept-Ranges": "bytes"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        routes = {"/api/query": api_query, "/api/set": api_set, "/api/compare": api_compare}
        if path not in routes:
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n > 65536:
                raise ValueError("body too large")
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except ValueError as exc:
            return self._json({"error": f"bad request: {exc}"}, 400)
        try:
            self._json(routes[path](body))
        except Exception as exc:  # never kill the server mid-demo
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main() -> None:
    global ENGINE, SCALE, STATS, CREDITS
    ap = argparse.ArgumentParser(description="read-only mmdb web explorer")
    ap.add_argument("--scale", choices=sorted(SCALES, key=SCALES.get), default="25k",
                    help="which checkpoint under data/scales/ to open (default 25k)")
    ap.add_argument("--port", type=int, default=8513)
    args = ap.parse_args()

    scale_dir = os.path.join(SCALES_DIR, args.scale)
    if not os.path.isdir(scale_dir):
        sys.exit(f"no catalog at {scale_dir}; build it first with: python scripts/ingest.py --scale {args.scale}")
    SCALE = args.scale
    stats_path = os.path.join(scale_dir, "dataset_stats.json")
    if os.path.isfile(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            STATS = json.load(f)
    CREDITS = load_credits()
    # Same construction as `python -m mmdb --scale <scale>`.
    ENGINE = Engine(catalog_dir=os.path.join(scale_dir, "catalog"), index_dir=os.path.join(scale_dir, "indexes"))

    httpd = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mmdb viewer: {args.scale} checkpoint, http://127.0.0.1:{args.port}  (Ctrl-C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        with LOCK:
            ENGINE.close()


if __name__ == "__main__":
    main()
