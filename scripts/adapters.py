"""Pure, network-free conversion of iNaturalist observations and
Xeno-canto recordings into this project's catalog metadata. Kept separate
from the downloader so it can be unit-tested without the network.

Only real source metadata is used; nothing here is fabricated. Free-text
fields (descriptions, remarks, place names) are deliberately dropped so
every metadata JSON stays small and bounded (see MAX_METADATA_BYTES).
"""

import calendar
import json
import random
from datetime import datetime
from zoneinfo import ZoneInfo

from mmdb.config import TAXON_GROUP_FIELD_WIDTH

# The one geographic scope for both media types (Southern California).
BOX = {"lat_min": 32.5, "lat_max": 34.5, "lng_min": -120.5, "lng_max": -117.0}

INAT_LICENSES = ("cc0", "cc-by", "cc-by-nc")
INAT_ICONIC_TAXA = [
    "Aves", "Plantae", "Insecta", "Mollusca", "Animalia", "Reptilia", "Mammalia",
    "Arachnida", "Actinopterygii", "Chromista", "Fungi", "Amphibia", "Protozoa",
]

XC_GROUP_TO_TAXON_GROUP = {
    "birds": "Aves",
    "frogs": "Amphibia",
    "bats": "Mammalia",
    "land mammals": "Mammalia",
    "grasshoppers": "Insecta",
    None: "Unknown",
    "": "Unknown",
}
UNKNOWN_TAXON_GROUP = "Unknown"

MAX_AUDIO_SECONDS = 60
SPECIES_MAX_CHARS = 60
CALL_TYPE_MAX_CHARS = 40
MAX_METADATA_BYTES = 1024  # far below the ~4KB heap-page record limit

XC_LOCAL_TZ = ZoneInfo("America/Los_Angeles")


# -- shared helpers ------------------------------------------------------------

def check_taxon_group(value: str) -> str:
    """taxon_group is the composite B+ tree's string key: it must be ASCII
    and fit TAXON_GROUP_FIELD_WIDTH bytes, or keys.py would truncate it."""
    if not value.isascii() or len(value) > TAXON_GROUP_FIELD_WIDTH:
        raise ValueError(f"taxon_group {value!r} is not <= {TAXON_GROUP_FIELD_WIDTH} ASCII chars")
    return value


def truncate(text: str | None, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n].rstrip()


def check_metadata_size(metadata: dict) -> dict:
    size = len(json.dumps(metadata, separators=(",", ":")).encode("utf-8"))
    if size > MAX_METADATA_BYTES:
        raise ValueError(f"metadata is {size} bytes, over the {MAX_METADATA_BYTES}-byte budget")
    return metadata


def in_box(lat: float, lng: float) -> bool:
    return BOX["lat_min"] <= lat <= BOX["lat_max"] and BOX["lng_min"] <= lng <= BOX["lng_max"]


# -- iNaturalist ---------------------------------------------------------------

def inat_timestamp(obs: dict) -> int | None:
    """Epoch seconds from time_observed_at (an ISO time with UTC offset);
    else observed_on at 00:00 UTC (same convention as the query language's
    'YYYY-MM-DD' literals); else None."""
    t = obs.get("time_observed_at")
    if t:
        try:
            return int(datetime.fromisoformat(t).timestamp())
        except ValueError:
            pass
    d = obs.get("observed_on")
    if d:
        try:
            return calendar.timegm(datetime.strptime(d, "%Y-%m-%d").timetuple())
        except ValueError:
            pass
    return None


def inat_pick_photo(obs: dict) -> dict | None:
    for ph in obs.get("photos") or []:
        if ph.get("license_code") in INAT_LICENSES and ph.get("url"):
            return ph
    return None


def inat_small_url(photo: dict) -> str:
    return photo["url"].replace("/square.", "/small.")


def inat_lat_lng(obs: dict) -> tuple[float, float] | None:
    coords = (obs.get("geojson") or {}).get("coordinates")
    if coords and len(coords) == 2:
        return float(coords[1]), float(coords[0])
    loc = obs.get("location")
    if loc and "," in loc:
        lat, lng = loc.split(",", 1)
        return float(lat), float(lng)
    return None


def inat_reject_reason(obs: dict) -> str | None:
    """Why an observation can't be used, or None if it can."""
    if obs.get("obscured"):
        return "obscured"
    if obs.get("quality_grade") not in (None, "research"):
        return "not_research_grade"
    taxon = obs.get("taxon") or {}
    if taxon.get("iconic_taxon_name") not in INAT_ICONIC_TAXA:
        return "no_iconic_taxon"
    if inat_pick_photo(obs) is None:
        return "no_licensed_photo"
    ll = inat_lat_lng(obs)
    if ll is None or not in_box(*ll):
        return "no_location"
    if inat_timestamp(obs) is None:
        return "no_date"
    return None


def inat_record(obs: dict) -> dict:
    """Compact per-observation record kept in the selection file: what the
    downloader and ingest need, nothing else."""
    taxon = obs["taxon"]
    photo = inat_pick_photo(obs)
    lat, lng = inat_lat_lng(obs)
    user = obs.get("user") or {}
    return {
        "obs_id": obs["id"],
        "photo_id": photo["id"],
        "photo_url": inat_small_url(photo),
        "taxon_group": check_taxon_group(taxon["iconic_taxon_name"]),
        "species": truncate(taxon.get("preferred_common_name") or taxon.get("name"), SPECIES_MAX_CHARS),
        "lat": round(lat, 5),
        "lng": round(lng, 5),
        "timestamp": inat_timestamp(obs),
        "creator": user.get("name") or user.get("login") or "",
        "license": photo["license_code"],
        "url": f"https://www.inaturalist.org/observations/{obs['id']}",
    }


def inat_metadata(rec: dict, width: int, height: int) -> dict:
    return check_metadata_size({
        "taxon_group": rec["taxon_group"],
        "species": rec["species"],
        "lat": rec["lat"],
        "lng": rec["lng"],
        "width": int(width),
        "height": int(height),
    })


def allocate(total: int, weights: dict) -> dict:
    """Largest-remainder apportionment of `total` across `weights`: the
    result sums exactly to `total` and each share is within 1 of exact."""
    wsum = sum(weights.values())
    if wsum == 0 or total == 0:
        return {k: 0 for k in weights}
    exact = {k: total * w / wsum for k, w in weights.items()}
    out = {k: int(v) for k, v in exact.items()}
    leftover = total - sum(out.values())
    for k in sorted(exact, key=lambda k: (exact[k] - out[k], weights[k]), reverse=True)[:leftover]:
        out[k] += 1
    return out


def nested_order(ids: list, seed: int) -> list:
    """Deterministic shuffle: prefixes of the result are the nested scale
    subsets (5k is a prefix of 10k is a prefix of 25k)."""
    out = sorted(ids)
    random.Random(seed).shuffle(out)
    return out


# -- Xeno-canto ----------------------------------------------------------------

def xc_length_seconds(length: str) -> int:
    total = 0
    for part in str(length).split(":"):
        total = total * 60 + int(part)
    return total


def xc_taxon_group(grp) -> str:
    return check_taxon_group(XC_GROUP_TO_TAXON_GROUP.get(grp, UNKNOWN_TAXON_GROUP))


def xc_timestamp(rec: dict) -> int | None:
    """XC date/time are local recording time. Unknown time ('?', '') ->
    00:00 local; a '00' month/day -> 01; an unusable year -> None."""
    date = str(rec.get("date") or "")
    try:
        y, m, d = (int(x) for x in date.split("-"))
    except ValueError:
        return None
    if y < 1900:
        return None
    m, d = max(m, 1), max(d, 1)
    hh, mm = 0, 0
    t = str(rec.get("time") or "")
    if ":" in t:
        try:
            hh, mm = (int(x) for x in t.split(":")[:2])
            if not (0 <= hh < 24 and 0 <= mm < 60):
                hh, mm = 0, 0
        except ValueError:
            hh, mm = 0, 0
    try:
        return int(datetime(y, m, d, hh, mm, tzinfo=XC_LOCAL_TZ).timestamp())
    except ValueError:
        return None


def xc_reject_reason(rec: dict) -> str | None:
    if not rec.get("file"):
        return "no_file"
    try:
        if xc_length_seconds(rec.get("length", "")) > MAX_AUDIO_SECONDS:
            return "too_long"
    except ValueError:
        return "bad_length"
    try:
        lat, lng = float(rec.get("lat")), float(rec.get("lon"))  # v3: 'lon', not 'lng'
    except (TypeError, ValueError):
        return "no_location"
    if not in_box(lat, lng):
        return "no_location"
    if xc_timestamp(rec) is None:
        return "no_date"
    return None


def xc_record(rec: dict) -> dict:
    lic = rec.get("lic") or ""
    return {
        "xc_id": str(rec["id"]),
        "file_url": rec["file"] if rec["file"].startswith("http") else "https:" + rec["file"],
        "file_ext": ((rec.get("file-name") or "x.mp3").rsplit(".", 1)[-1] or "mp3").lower(),
        "taxon_group": xc_taxon_group(rec.get("grp")),
        "species": truncate(rec.get("en") or f"{rec.get('gen', '')} {rec.get('sp', '')}", SPECIES_MAX_CHARS),
        "lat": round(float(rec["lat"]), 5),
        "lng": round(float(rec["lon"]), 5),
        "quality": rec.get("q") or "",
        "call_type": truncate((rec.get("type") or "").lower(), CALL_TYPE_MAX_CHARS),
        "length_s": xc_length_seconds(rec["length"]),
        "timestamp": xc_timestamp(rec),
        "creator": rec.get("rec") or "",
        "license": ("https:" + lic) if lic.startswith("//") else lic,
        "url": ("https:" + rec["url"]) if str(rec.get("url", "")).startswith("//") else rec.get("url", ""),
    }


def xc_metadata(rec: dict, duration: float) -> dict:
    return check_metadata_size({
        "taxon_group": rec["taxon_group"],
        "species": rec["species"],
        "lat": rec["lat"],
        "lng": rec["lng"],
        "quality": rec["quality"],
        "call_type": rec["call_type"],
        "duration": round(float(duration), 2),
    })
