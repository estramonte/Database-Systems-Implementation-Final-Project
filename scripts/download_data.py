#!/usr/bin/env python3
"""Fetch the real Southern California wildlife dataset.

Images: iNaturalist research-grade observations with a CC0 / CC-BY /
CC-BY-NC photo, unobscured coordinates, inside adapters.BOX. The sample
is stratified so its iconic-taxon mix matches the full box (taxon shares
measured by count queries), and within each taxon it is spread across
observation-year windows in proportion to how many observations each
year has. Within one (taxon, year) cell, observations are drawn from
pages starting at random `id_above` jump points (never newest-first),
taking a random subset of each page so no single upload batch dominates.
`id_above` cursoring also sidesteps the API's 10k paging cap.

Audio: Xeno-canto API v3, quality better than C (A or B), whole clips
<= 60 s only (longer ones are counted and excluded).

Everything is resumable: every API response is cached under data/raw/,
the selection is written once and reused, and downloaded media are
recorded in manifests so reruns only fetch what is missing.

    python scripts/download_data.py               # both sources
    python scripts/download_data.py --source inat
    python scripts/download_data.py --source xc   # needs env XC_API_KEY

The Xeno-canto key is read only from the XC_API_KEY environment variable
and is never printed, logged or written to disk.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mmdb.config import DATA_DIR, MEDIA_DIR, PROJECT_ROOT, QUERIES_DIR, SCALES
from scripts import adapters as ad

SEED = 513
USER_AGENT = "mmdb-dataset-builder/1.0 (university database-systems course project; python-requests)"

RAW_DIR = os.path.join(DATA_DIR, "raw")
INAT_API_CACHE = os.path.join(RAW_DIR, "inat", "api")
XC_API_CACHE = os.path.join(RAW_DIR, "xc", "api")
INAT_SELECTION = os.path.join(RAW_DIR, "inat_selection.json")
INAT_DOWNLOADS = os.path.join(RAW_DIR, "inat_downloads.json")
XC_SELECTION = os.path.join(RAW_DIR, "xc_selection.json")
XC_DOWNLOADS = os.path.join(RAW_DIR, "xc_downloads.json")
ATTRIBUTION_CSV = os.path.join(DATA_DIR, "ATTRIBUTION.csv")

IMAGE_DIR = os.path.join(MEDIA_DIR, "image")
AUDIO_DIR = os.path.join(MEDIA_DIR, "audio")
HOLDOUT_IMAGE_DIR = os.path.join(QUERIES_DIR, "image")
HOLDOUT_AUDIO_DIR = os.path.join(QUERIES_DIR, "audio")

N_IMAGE_POOL = max(SCALES.values())  # 25,000: the largest nested checkpoint
N_IMAGE_HOLDOUT = 20
N_AUDIO_HOLDOUT = 10
PHOTO_WORKERS = 4

INAT_API = "https://api.inaturalist.org/v1/observations"
INAT_BASE = {
    "swlat": ad.BOX["lat_min"], "swlng": ad.BOX["lng_min"],
    "nelat": ad.BOX["lat_max"], "nelng": ad.BOX["lng_max"],
    "photos": "true", "quality_grade": "research",
    "photo_license": ",".join(ad.INAT_LICENSES),
    "geoprivacy": "open", "taxon_geoprivacy": "open",  # excludes obscured coordinates
}
XC_API = "https://xeno-canto.org/api/3/recordings"
XC_QUERY = (f'box:{ad.BOX["lat_min"]},{ad.BOX["lng_min"]},{ad.BOX["lat_max"]},{ad.BOX["lng_max"]} '
            'q:">C"')

PER_CELL_TAKE = 40  # max observations taken from one random-jump page


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


class Throttle:
    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            delay = self.min_interval - (time.monotonic() - self._last)
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


# -- iNaturalist: API sampling ---------------------------------------------------

class INatClient:
    def __init__(self):
        self.session = _session()
        self.throttle = Throttle(1.05)  # <= 1 request/second
        self.requests_made = 0
        self.cache_hits = 0

    def get(self, params: dict) -> dict:
        params = {**INAT_BASE, **params}
        key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
        path = os.path.join(INAT_API_CACHE, key[:2], key + ".json")
        cached = read_json(path)
        if cached is not None:
            self.cache_hits += 1
            return cached["response"]
        for attempt in range(6):
            self.throttle.wait()
            try:
                r = self.session.get(INAT_API, params=params, timeout=90)
            except requests.RequestException as exc:
                log(f"  iNat request error ({exc}); retry {attempt + 1}")
                time.sleep(5 * (attempt + 1))
                continue
            self.requests_made += 1
            if r.status_code == 200:
                data = r.json()
                write_json(path, {"params": params, "response": data})
                return data
            log(f"  iNat HTTP {r.status_code}: {r.text[:300]}; retry {attempt + 1}")
            time.sleep(10 * (attempt + 1) if r.status_code in (429, 503) else 5)
        raise RuntimeError(f"iNat API failed repeatedly for {params}")


def _year_windows() -> list[tuple[str, str, str]]:
    windows = [("pre2012", "1900-01-01", "2011-12-31")]
    for y in range(2012, date.today().year + 1):
        windows.append((str(y), f"{y}-01-01", f"{y}-12-31"))
    return windows


def _cell_params(taxon: str, d1: str, d2: str) -> dict:
    return {"iconic_taxa": taxon, "d1": d1, "d2": d2, "order_by": "id", "order": "asc"}


def _sample_cell(client: INatClient, taxon: str, window, total: int, min_id: int, need: int,
                 rng: random.Random) -> dict[int, dict]:
    """Up to `need` usable observations (obs_id -> raw obs) from one
    (taxon, year) cell, drawn via random id_above jumps."""
    label, d1, d2 = window
    base = _cell_params(taxon, d1, d2)
    got: dict[int, dict] = {}

    def usable(results):
        return [o for o in results if ad.inat_reject_reason(o) is None
                and o["taxon"]["iconic_taxon_name"] == taxon and o["id"] not in got]

    if total <= max(600, 3 * need):
        # small cell: page through all of it (id_above cursor, no paging cap)
        cursor = min_id - 1
        while True:
            page = client.get({**base, "per_page": 200, "id_above": cursor})["results"]
            if not page:
                break
            for o in usable(page):
                got[o["id"]] = o
            cursor = page[-1]["id"]
            if len(page) < 200:
                break
        if len(got) > need:
            keep = rng.sample(sorted(got), need)
            got = {k: got[k] for k in keep}
        return got

    max_id = client.get({**base, "per_page": 1, "order": "desc"})["results"][0]["id"]
    max_jumps = 4 * math.ceil(need / PER_CELL_TAKE) + 20
    for _ in range(max_jumps):
        if len(got) >= need:
            break
        jump = rng.randint(min_id - 1, max_id - 1)
        page = client.get({**base, "per_page": 200, "id_above": jump})["results"]
        cand = usable(page)
        rng.shuffle(cand)
        for o in cand[:min(PER_CELL_TAKE, need - len(got))]:
            got[o["id"]] = o
    return got


def inat_select(client: INatClient) -> dict:
    sel = read_json(INAT_SELECTION)
    if sel is not None:
        log(f"iNat selection already exists ({len(sel['order'])} pool + {len(sel['holdouts'])} holdouts); reusing")
        return sel

    windows = _year_windows()
    log(f"iNat: counting {len(ad.INAT_ICONIC_TAXA)} taxa x {len(windows)} year windows...")
    cells = {}
    for taxon in ad.INAT_ICONIC_TAXA:
        for w in windows:
            data = client.get({**_cell_params(taxon, w[1], w[2]), "per_page": 1})
            total = int(data["total_results"])
            cells[(taxon, w[0])] = {"total": total, "min_id": data["results"][0]["id"] if total else None}
        log(f"  {taxon}: {sum(cells[(taxon, w[0])]['total'] for w in windows):,} observations")

    taxon_totals = {t: sum(cells[(t, w[0])]["total"] for w in windows) for t in ad.INAT_ICONIC_TAXA}
    n_target = N_IMAGE_POOL + N_IMAGE_HOLDOUT
    taxon_quota = ad.allocate(n_target, taxon_totals)
    log(f"taxon quotas for {n_target}: {taxon_quota}")

    records, primaries, reserves = {}, [], defaultdict(list)
    shortfall = Counter()
    for taxon in ad.INAT_ICONIC_TAXA:
        win_quota = ad.allocate(taxon_quota[taxon], {w[0]: cells[(taxon, w[0])]["total"] for w in windows})
        for w in windows:
            q = win_quota[w[0]]
            if q == 0:
                continue
            c = cells[(taxon, w[0])]
            need = q + math.ceil(0.05 * q) + 2  # primaries + reserves for refilling failures
            rng = random.Random(f"{SEED}:{taxon}:{w[0]}")
            got = _sample_cell(client, taxon, w, c["total"], c["min_id"], need, rng)
            ids = sorted(got)
            rng.shuffle(ids)
            for oid in ids:
                records[str(oid)] = ad.inat_record(got[oid])
            primaries += ids[:q]
            reserves[taxon] += ids[q:]
            if len(ids) < q:
                shortfall[taxon] += q - len(ids)
        log(f"  sampled {taxon}: {sum(1 for p in primaries if records[str(p)]['taxon_group'] == taxon)} "
            f"(quota {taxon_quota[taxon]}), reserves {len(reserves[taxon])}; "
            f"{client.requests_made} requests, {client.cache_hits} cache hits so far")

    # Top up any taxon short of its quota from its own reserves.
    for taxon, missing in shortfall.items():
        take = reserves[taxon][:missing]
        reserves[taxon] = reserves[taxon][missing:]
        primaries += take
        log(f"  {taxon}: topped up {len(take)} of {missing} short from reserves")

    rng = random.Random(SEED)
    primaries = sorted(set(primaries))
    holdouts = sorted(rng.sample(primaries, N_IMAGE_HOLDOUT))
    pool = ad.nested_order([p for p in primaries if p not in set(holdouts)], SEED)[:N_IMAGE_POOL]
    sel = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "box": ad.BOX, "params": INAT_BASE, "seed": SEED,
        "taxon_totals_in_box": taxon_totals,
        "taxon_quota": taxon_quota,
        "cells": {f"{t}|{w}": v for (t, w), v in cells.items()},
        "order": pool,  # nested scale subsets are prefixes of this list
        "holdouts": holdouts,
        "reserves": dict(reserves),
        "replacements": [],
        "records": records,
    }
    write_json(INAT_SELECTION, sel)
    log(f"iNat selection written: {len(pool)} pool + {len(holdouts)} holdouts, "
        f"{sum(len(v) for v in reserves.values())} reserves")
    return sel


# -- iNaturalist: photo download -------------------------------------------------

def _download_photo(session: requests.Session, url: str, dest: str) -> tuple[bool, str, tuple]:
    last = ""
    for attempt in range(3):
        try:
            r = session.get(url, timeout=60)
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
                time.sleep(2 * (attempt + 1))
                continue
            with Image.open(io.BytesIO(r.content)) as im:
                fmt = im.format
                im.load()
                im.convert("RGB")
                size = im.size
            if fmt != "JPEG":
                return False, f"not a JPEG ({fmt})", ()
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(r.content)
            os.replace(tmp, dest)
            return True, "", (size[0], size[1], len(r.content))
        except requests.RequestException as exc:
            last = f"request error: {exc}"
        except Exception as exc:  # decode failure
            return False, f"decode error: {exc}", ()
        time.sleep(2 * (attempt + 1))
    return False, last, ()


def inat_download(sel: dict) -> dict:
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(HOLDOUT_IMAGE_DIR, exist_ok=True)
    man = read_json(INAT_DOWNLOADS, {"ok": {}, "failed": {}})
    session = _session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=PHOTO_WORKERS))

    def dest_for(oid: int, holdout: bool) -> tuple[str, str]:
        rel_dir = "queries/image" if holdout else "data/media/image"
        rel = f"{rel_dir}/inat_{oid}.jpg"
        return rel, os.path.join(PROJECT_ROOT, rel)

    def job(slot):
        kind, idx, oid = slot
        rel, dest = dest_for(oid, kind == "holdout")
        ok, err, info = _download_photo(session, sel["records"][str(oid)]["photo_url"], dest)
        return slot, rel, ok, err, info

    rounds = 0
    while True:
        rounds += 1
        slots = [("holdout", i, o) for i, o in enumerate(sel["holdouts"])] + \
                [("pool", i, o) for i, o in enumerate(sel["order"])]
        todo = [s for s in slots if str(s[2]) not in man["ok"]]
        if not todo:
            break
        log(f"iNat photos: {len(slots) - len(todo)}/{len(slots)} done, {len(todo)} to fetch (round {rounds})")
        t0, done, failures = time.time(), 0, []
        with ThreadPoolExecutor(max_workers=PHOTO_WORKERS) as ex:
            for batch_start in range(0, len(todo), 400):
                batch = todo[batch_start:batch_start + 400]
                for slot, rel, ok, err, info in ex.map(job, batch):
                    oid = str(slot[2])
                    if ok:
                        man["ok"][oid] = {"path": rel, "width": info[0], "height": info[1], "bytes": info[2]}
                        man["failed"].pop(oid, None)
                    else:
                        man["failed"][oid] = err
                        failures.append(slot)
                done += len(batch)
                write_json(INAT_DOWNLOADS, man)
                rate = done / max(time.time() - t0, 1e-6)
                log(f"  {done}/{len(todo)} fetched ({rate:.1f}/s, ETA {(len(todo) - done) / rate / 60:.1f} min), "
                    f"{len(failures)} failed")

        # Refill: replace each failed slot in place with a reserve of the same taxon,
        # so the nested prefixes and the taxon mix are preserved.
        for kind, idx, oid in failures:
            taxon = sel["records"][str(oid)]["taxon_group"]
            if not sel["reserves"].get(taxon):
                raise RuntimeError(f"no {taxon} reserves left to replace failed obs {oid}")
            new = sel["reserves"][taxon].pop(0)
            target = sel["holdouts"] if kind == "holdout" else sel["order"]
            target[idx] = new
            sel["replacements"].append({"slot": kind, "index": idx, "failed": oid, "replacement": new,
                                        "reason": man["failed"][str(oid)]})
            log(f"  replaced failed {kind}[{idx}] obs {oid} ({man['failed'][str(oid)]}) with {new}")
        if failures:
            write_json(INAT_SELECTION, sel)
        if rounds > 10:
            raise RuntimeError("photo downloads keep failing; giving up after 10 rounds")
    log(f"iNat photos complete: {len(sel['order'])} pool + {len(sel['holdouts'])} holdouts; "
        f"{len(sel['replacements'])} replacements so far")
    return man


def write_query_jpg(sel: dict) -> None:
    src = os.path.join(HOLDOUT_IMAGE_DIR, f"inat_{sel['holdouts'][0]}.jpg")
    shutil.copyfile(src, os.path.join(PROJECT_ROOT, "query.jpg"))
    log(f"wrote query.jpg from held-out iNat observation {sel['holdouts'][0]}")


# -- Xeno-canto ------------------------------------------------------------------

class XCClient:
    def __init__(self):
        key = os.environ.get("XC_API_KEY")
        if not key:
            raise SystemExit("XC_API_KEY is not set in the environment")
        self._key = key
        self.session = _session()
        self.throttle = Throttle(1.05)

    def scrub(self, text) -> str:
        return str(text).replace(self._key, "<REDACTED>")

    def page(self, n: int) -> dict:
        path = os.path.join(XC_API_CACHE, f"page_{n:03d}.json")
        cached = read_json(path)
        if cached is not None and cached.get("query") == XC_QUERY:
            return cached["response"]
        for attempt in range(6):
            self.throttle.wait()
            try:
                r = self.session.get(XC_API, params={"query": XC_QUERY, "page": n, "per_page": 500,
                                                     "key": self._key}, timeout=120)
            except requests.RequestException as exc:
                log(self.scrub(f"  XC request error ({exc}); retry {attempt + 1}"))
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 200:
                text = r.text
                if self._key in text:  # never persist the key, even if echoed back
                    text = self.scrub(text)
                data = json.loads(text)
                write_json(path, {"query": XC_QUERY, "page": n, "response": data})
                return data
            log(self.scrub(f"  XC HTTP {r.status_code}: {r.text[:300]}; retry {attempt + 1}"))
            time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"Xeno-canto API failed repeatedly for page {n}")


def xc_select(client: XCClient) -> dict:
    sel = read_json(XC_SELECTION)
    if sel is not None:
        log(f"XC selection already exists ({len(sel['ingest'])} ingest + {len(sel['holdouts'])} holdouts); reusing")
        return sel
    first = client.page(1)
    num_records = int(first["numRecordings"])  # v3 returns this as a string
    num_pages = int(first["numPages"])
    recs = list(first["recordings"])
    for n in range(2, num_pages + 1):
        recs += client.page(n)["recordings"]
    log(f"XC: {num_records} recordings reported, {len(recs)} fetched over {num_pages} pages")

    rejected = Counter()
    kept = {}
    for r in recs:
        reason = ad.xc_reject_reason(r)
        if reason:
            rejected[reason] += 1
            continue
        kept[str(r["id"])] = ad.xc_record(r)
    ids = sorted(kept, key=int)
    holdouts = sorted(random.Random(SEED).sample(ids, N_AUDIO_HOLDOUT), key=int)
    hold = set(holdouts)
    sel = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "query": XC_QUERY, "num_recordings_reported": num_records, "num_fetched": len(recs),
        "max_seconds": ad.MAX_AUDIO_SECONDS,
        "rejected": dict(rejected),
        "excluded_over_60s": rejected.get("too_long", 0),
        "holdouts": holdouts,
        "ingest": [i for i in ids if i not in hold],
        "records": kept,
    }
    write_json(XC_SELECTION, sel)
    log(f"XC selection: {len(kept)} kept ({len(sel['ingest'])} ingest + {len(holdouts)} holdouts); "
        f"rejected {dict(rejected)}")
    return sel


def _verify_audio(path: str) -> float:
    """Decode-check an audio file; returns its duration in seconds."""
    import soundfile as sf
    info = sf.info(path)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError("empty audio")
    sf.read(path, frames=min(info.frames, info.samplerate), dtype="float32")
    return info.frames / info.samplerate


def xc_download(sel: dict) -> dict:
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(HOLDOUT_AUDIO_DIR, exist_ok=True)
    man = read_json(XC_DOWNLOADS, {"ok": {}, "failed": {}})
    session = _session()
    throttle = Throttle(1.05)

    def fetch(xc_id: str, holdout: bool) -> bool:
        rec = sel["records"][xc_id]
        rel_dir = "queries/audio" if holdout else "data/media/audio"
        rel = f"{rel_dir}/XC{xc_id}.{rec['file_ext']}"
        dest = os.path.join(PROJECT_ROOT, rel)
        err = ""
        for attempt in range(3):
            throttle.wait()
            try:
                r = session.get(rec["file_url"], timeout=180)
            except requests.RequestException as exc:
                err = f"request error: {exc}"
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code != 200:
                err = f"HTTP {r.status_code}"
                time.sleep(3 * (attempt + 1))
                continue
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(r.content)
            try:
                duration = _verify_audio(tmp)
            except Exception as exc:
                os.remove(tmp)
                err = f"decode error: {exc}"
                break
            os.replace(tmp, dest)
            man["ok"][xc_id] = {"path": rel, "bytes": len(r.content), "duration": round(duration, 3)}
            man["failed"].pop(xc_id, None)
            return True
        man["failed"][xc_id] = err
        return False

    # holdouts first; a failed holdout is replaced by a clip taken off the ingest list
    i = 0
    while i < len(sel["holdouts"]):
        xc_id = sel["holdouts"][i]
        if xc_id not in man["ok"] and not fetch(xc_id, True):
            new = sel["ingest"].pop()
            log(f"  holdout XC{xc_id} failed ({man['failed'][xc_id]}); replaced with XC{new}")
            sel["holdouts"][i] = new
            write_json(XC_SELECTION, sel)
            continue
        i += 1
    todo = [x for x in sel["ingest"] if x not in man["ok"] and x not in man["failed"]]
    log(f"XC clips: {len(sel['ingest']) - len(todo)}/{len(sel['ingest'])} already handled, {len(todo)} to fetch")
    t0 = time.time()
    for n, xc_id in enumerate(todo, 1):
        fetch(xc_id, False)
        if n % 50 == 0 or n == len(todo):
            write_json(XC_DOWNLOADS, man)
            rate = n / (time.time() - t0)
            log(f"  {n}/{len(todo)} ({rate:.2f}/s, ETA {(len(todo) - n) / rate / 60:.1f} min), "
                f"{len(man['failed'])} failed")
    write_json(XC_DOWNLOADS, man)
    log(f"XC clips complete: {sum(1 for x in sel['ingest'] if x in man['ok'])} ingestable, "
        f"{len(man['failed'])} failed")
    return man


def write_sample_wav(sel: dict, man: dict) -> None:
    """sample.wav (the spec's example file name) from a held-out clip:
    prefer one whose license allows derivatives (no 'nd') and that is
    already WAV, then convert to 16-bit PCM WAV."""
    import soundfile as sf
    holdouts = sel["holdouts"]
    ranked = sorted(holdouts, key=lambda x: ("-nd" in sel["records"][x]["license"],
                                             sel["records"][x]["file_ext"] != "wav", int(x)))
    pick = ranked[0]
    y, sr = sf.read(os.path.join(PROJECT_ROOT, man["ok"][pick]["path"]), dtype="float32")
    sf.write(os.path.join(PROJECT_ROOT, "sample.wav"), y, sr, subtype="PCM_16")
    log(f"wrote sample.wav from held-out XC{pick} ({sel['records'][pick]['license']})")


# -- attribution -----------------------------------------------------------------

def write_attribution() -> int:
    rows = []
    isel, iman = read_json(INAT_SELECTION), read_json(INAT_DOWNLOADS)
    if isel and iman:
        for oid in list(isel["holdouts"]) + list(isel["order"]):
            d = iman["ok"].get(str(oid))
            if d:
                r = isel["records"][str(oid)]
                rows.append([d["path"], "iNaturalist", r["obs_id"], r["creator"], r["license"], r["url"]])
    xsel, xman = read_json(XC_SELECTION), read_json(XC_DOWNLOADS)
    if xsel and xman:
        for xc_id in list(xsel["holdouts"]) + list(xsel["ingest"]):
            d = xman["ok"].get(xc_id)
            if d:
                r = xsel["records"][xc_id]
                rows.append([d["path"], "xeno-canto", f"XC{xc_id}", r["creator"], r["license"], r["url"]])
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(ATTRIBUTION_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["media_id", "source", "source_id", "creator", "license", "url"])
        w.writerows(rows)
    log(f"wrote {ATTRIBUTION_CSV} ({len(rows)} rows)")
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["inat", "xc", "all"], default="all")
    args = p.parse_args()
    if args.source in ("inat", "all"):
        client = INatClient()
        sel = inat_select(client)
        inat_download(sel)
        write_query_jpg(sel)
        log(f"iNat API: {client.requests_made} requests made, {client.cache_hits} served from cache")
    if args.source in ("xc", "all"):
        xsel = xc_select(XCClient())
        xman = xc_download(xsel)
        write_sample_wav(xsel, xman)
    write_attribution()
    log("done")


if __name__ == "__main__":
    main()
