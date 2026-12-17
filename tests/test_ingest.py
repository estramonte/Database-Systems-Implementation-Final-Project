"""Tests for the iNaturalist / Xeno-canto adapters (scripts/adapters.py):
real-metadata mapping, timestamps, filtering, and the sampling helpers."""

import json
from datetime import datetime, timezone

import pytest

from scripts import adapters as ad


def _inat_obs(**over):
    obs = {
        "id": 420650283,
        "quality_grade": "research",
        "obscured": False,
        "observed_on": "2026-12-17",
        "time_observed_at": "2026-12-17T11:17:22-08:00",
        "location": "33.5707200317,-117.5955865835",
        "geojson": {"type": "Point", "coordinates": [-117.5955865835, 33.5707200317]},
        "taxon": {"name": "Columba livia", "preferred_common_name": "Rock Pigeon", "iconic_taxon_name": "Aves"},
        "user": {"login": "mecon", "name": None},
        "description": "a long free-text description " * 200,
        "place_guess": "Somewhere, CA",
        "photos": [{"id": 775443275, "license_code": "cc-by-nc",
                    "url": "https://inaturalist-open-data.s3.amazonaws.com/photos/775443275/square.jpg"}],
    }
    obs.update(over)
    return obs


def _xc_rec(**over):
    rec = {
        "id": "1105200", "gen": "Melospiza", "sp": "melodia", "en": "Song Sparrow", "grp": "birds",
        "lat": "33.6623", "lon": "-117.845", "q": "A", "type": "Song", "length": "0:29",
        "date": "2025-04-23", "time": "07:12", "rec": "Sarah Mahie",
        "lic": "//creativecommons.org/licenses/by-nc-sa/4.0/", "url": "//xeno-canto.org/1105200",
        "file": "https://xeno-canto.org/1105200/download", "file-name": "XC1105200-song.mp3",
        "rmk": "free-text remarks " * 100,
    }
    rec.update(over)
    return rec


# -- iNaturalist ---------------------------------------------------------------

def test_inat_metadata_has_only_real_structured_fields():
    rec = ad.inat_record(_inat_obs())
    meta = ad.inat_metadata(rec, 240, 180)
    assert meta == {"taxon_group": "Aves", "species": "Rock Pigeon", "lat": 33.57072, "lng": -117.59559,
                    "width": 240, "height": 180}
    assert len(json.dumps(meta)) < ad.MAX_METADATA_BYTES  # free text (description) never included
    assert rec["photo_url"].endswith("/small.jpg")
    assert rec["creator"] == "mecon" and rec["license"] == "cc-by-nc"


def test_inat_timestamp_prefers_time_observed_at_else_date_midnight_utc():
    assert ad.inat_timestamp(_inat_obs()) == int(datetime(2026, 12, 17, 19, 17, 22, tzinfo=timezone.utc).timestamp())
    no_time = _inat_obs(time_observed_at=None)
    assert ad.inat_timestamp(no_time) == int(datetime(2026, 12, 17, tzinfo=timezone.utc).timestamp())
    old = _inat_obs(time_observed_at=None, observed_on="1958-06-15")
    assert ad.inat_timestamp(old) < 0  # pre-1970 is representable (signed i64 header field)
    assert ad.inat_timestamp(_inat_obs(time_observed_at=None, observed_on=None)) is None


@pytest.mark.parametrize("over,reason", [
    ({"obscured": True}, "obscured"),
    ({"taxon": {"name": "x", "iconic_taxon_name": None}}, "no_iconic_taxon"),
    ({"photos": [{"id": 1, "license_code": "cc-by-nc-nd", "url": "u/square.jpg"}]}, "no_licensed_photo"),
    ({"geojson": {"coordinates": [-100.0, 40.0]}, "location": "40,-100"}, "no_location"),
    ({"time_observed_at": None, "observed_on": None}, "no_date"),
])
def test_inat_rejects_unusable_observations(over, reason):
    assert ad.inat_reject_reason(_inat_obs(**over)) == reason


def test_inat_accepts_good_observation_and_long_species_is_truncated():
    assert ad.inat_reject_reason(_inat_obs()) is None
    long_name = _inat_obs(taxon={"name": "x", "preferred_common_name": "A" * 100, "iconic_taxon_name": "Plantae"})
    assert len(ad.inat_record(long_name)["species"]) == ad.SPECIES_MAX_CHARS


# -- Xeno-canto ----------------------------------------------------------------

@pytest.mark.parametrize("grp,group", [
    ("birds", "Aves"), ("frogs", "Amphibia"), ("bats", "Mammalia"), ("land mammals", "Mammalia"),
    ("grasshoppers", "Insecta"), (None, "Unknown"), ("something new", "Unknown"),
])
def test_xc_group_mapping(grp, group):
    assert ad.xc_taxon_group(grp) == group


def test_xc_metadata_uses_lon_field_and_has_no_free_text():
    rec = ad.xc_record(_xc_rec())
    meta = ad.xc_metadata(rec, 29.04)
    assert meta == {"taxon_group": "Aves", "species": "Song Sparrow", "lat": 33.6623, "lng": -117.845,
                    "quality": "A", "call_type": "song", "duration": 29.04}
    assert rec["license"].startswith("https://creativecommons.org/")
    assert rec["url"] == "https://xeno-canto.org/1105200"
    assert rec["file_ext"] == "mp3"


def test_xc_length_filter_keeps_whole_clips_up_to_60s():
    assert ad.xc_length_seconds("1:00") == 60
    assert ad.xc_length_seconds("1:02:03") == 3723
    assert ad.xc_reject_reason(_xc_rec(length="1:00")) is None
    assert ad.xc_reject_reason(_xc_rec(length="1:01")) == "too_long"


def test_xc_timestamp_is_local_time_and_tolerates_unknowns():
    ts = ad.xc_timestamp(_xc_rec())
    assert ts == int(datetime(2025, 4, 23, 14, 12, tzinfo=timezone.utc).timestamp())  # 07:12 PDT
    assert ad.xc_timestamp(_xc_rec(time="?")) == int(datetime(2025, 4, 23, 7, tzinfo=timezone.utc).timestamp())
    assert ad.xc_timestamp(_xc_rec(date="2010-05-00")) is not None
    assert ad.xc_timestamp(_xc_rec(date="0000-00-00")) is None
    assert ad.xc_reject_reason(_xc_rec(date="0000-00-00")) == "no_date"


def test_xc_rejects_missing_or_out_of_box_location():
    assert ad.xc_reject_reason(_xc_rec(lat=None)) == "no_location"
    assert ad.xc_reject_reason(_xc_rec(lat="40.0", lon="-100.0")) == "no_location"


# -- shared --------------------------------------------------------------------

def test_taxon_group_must_fit_the_index_key():
    with pytest.raises(ValueError):
        ad.check_taxon_group("Actinopterygii-and-more")
    with pytest.raises(ValueError):
        ad.check_taxon_group("Ävés")


def test_metadata_size_budget_enforced():
    with pytest.raises(ValueError):
        ad.check_metadata_size({"species": "x" * 2000})


def test_allocate_is_exact_and_proportional():
    weights = {"Aves": 1_119_376, "Plantae": 1_230_892, "Insecta": 525_775, "Protozoa": 115}
    out = ad.allocate(25_020, weights)
    assert sum(out.values()) == 25_020
    total = sum(weights.values())
    for k, w in weights.items():
        assert abs(out[k] - 25_020 * w / total) < 1


def test_nested_order_is_deterministic_and_prefixes_are_nested():
    ids = list(range(1000, 2000))
    a, b = ad.nested_order(ids, 513), ad.nested_order(list(reversed(ids)), 513)
    assert a == b  # independent of input order
    assert sorted(a) == ids
    assert set(a[:100]) <= set(a[:250]) <= set(a[:1000])
    assert a[:100] != sorted(a[:100])  # actually shuffled, not newest/oldest-first
