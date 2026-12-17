import numpy as np

from mmdb.btree.btree import BPlusTree
from mmdb.btree.indexes import TaxonGroupTimestampIndex, ObjectIdIndex
from mmdb.btree.keys import TAXON_GROUP_TIMESTAMP_KEY_SIZE, OBJECT_ID_KEY_SIZE
from mmdb.catalog import Catalog
from mmdb.config import MEDIA_TYPE_IMAGE
from mmdb.storage.buffer_pool import BufferPool


def _make_catalog_with_indexes(tmp_path) -> tuple[Catalog, ObjectIdIndex, TaxonGroupTimestampIndex]:
    bp = BufferPool(capacity=500)
    cat = Catalog(
        bp,
        catalog_path=str(tmp_path / "catalog.heap"),
        image_vec_path=str(tmp_path / "image.vec"),
        audio_vec_path=str(tmp_path / "audio.vec"),
    )
    oid_index = ObjectIdIndex(BPlusTree(bp, "oid", str(tmp_path / "oid.btree"), key_size=OBJECT_ID_KEY_SIZE))
    taxon_index = TaxonGroupTimestampIndex(
        BPlusTree(bp, "taxon_ts", str(tmp_path / "taxon_ts.btree"), key_size=TAXON_GROUP_TIMESTAMP_KEY_SIZE)
    )
    cat.register_index(oid_index)
    cat.register_index(taxon_index)
    return cat, oid_index, taxon_index


def _vec():
    return np.ones(512, dtype=np.float32) / np.sqrt(512)


def test_object_id_index_lookup_matches_heap(tmp_path):
    cat, oid_index, _ = _make_catalog_with_indexes(tmp_path)
    oid = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/a.png", 10, _vec(), {"taxon_group": "Insecta"}, timestamp=100)
    rid = oid_index.lookup(oid)
    assert rid == cat.get_rid(oid)
    assert cat.heap.get(rid) is not None


def test_object_id_index_removed_on_delete(tmp_path):
    cat, oid_index, _ = _make_catalog_with_indexes(tmp_path)
    oid = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/a.png", 10, _vec(), {"taxon_group": "Insecta"}, timestamp=100)
    assert oid_index.lookup(oid) is not None
    cat.delete(oid)
    assert oid_index.lookup(oid) is None


def test_taxon_group_timestamp_index_range_query(tmp_path):
    cat, _, taxon_index = _make_catalog_with_indexes(tmp_path)
    oids = []
    for ts in [100, 200, 300, 400]:
        oids.append(cat.ingest_precomputed(
            MEDIA_TYPE_IMAGE, f"image/{ts}.png", 10, _vec(), {"taxon_group": "Insecta"}, timestamp=ts,
        ))
    cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/aves.jpg", 10, _vec(), {"taxon_group": "Aves"}, timestamp=250)

    all_insecta = taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Insecta")
    assert len(all_insecta) == 4

    windowed = taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Insecta", ts_low=150, ts_high=350)
    windowed_oids = {cat.heap.get(rid) for rid in windowed}
    assert len(windowed) == 2  # ts=200, ts=300


def test_taxon_group_timestamp_index_updates_on_delete(tmp_path):
    cat, _, taxon_index = _make_catalog_with_indexes(tmp_path)
    oid = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/a.png", 10, _vec(), {"taxon_group": "Insecta"}, timestamp=100)
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Insecta")) == 1
    cat.delete(oid)
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Insecta")) == 0


def test_vector_slot_liveness_tracking(tmp_path):
    cat, _, _ = _make_catalog_with_indexes(tmp_path)
    oid0 = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/a.png", 10, _vec(), {}, timestamp=1)
    oid1 = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/b.png", 10, _vec(), {}, timestamp=2)
    assert list(cat.live_vector_rows(MEDIA_TYPE_IMAGE)) == [0, 1]
    cat.delete(oid0)
    assert list(cat.live_vector_rows(MEDIA_TYPE_IMAGE)) == [1]
    assert cat.object_id_for_vector_row(MEDIA_TYPE_IMAGE, 1) == oid1


def test_taxon_group_index_orders_pre_1970_timestamps(tmp_path):
    """iNaturalist has observations back to the 1950s: negative epoch
    timestamps must sort before positive ones within one taxon_group."""
    cat, _, taxon_index = _make_catalog_with_indexes(tmp_path)
    one_day = 86_400
    for ts in (-365 * one_day * 12, -one_day, 0, one_day, 1_700_000_000):  # 1958 .. 2023
        cat.ingest_precomputed(MEDIA_TYPE_IMAGE, f"image/{ts}.jpg", 10, _vec(), {"taxon_group": "Aves"}, timestamp=ts)
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Aves", ts_high=-1)) == 2
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Aves", ts_low=0)) == 3
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Aves", ts_low=-one_day, ts_high=one_day)) == 3


def test_every_iconic_taxon_fits_the_key_width():
    from mmdb.btree.keys import encode_taxon_group
    from mmdb.config import TAXON_GROUP_FIELD_WIDTH
    from scripts.adapters import INAT_ICONIC_TAXA, UNKNOWN_TAXON_GROUP, XC_GROUP_TO_TAXON_GROUP

    groups = set(INAT_ICONIC_TAXA) | set(XC_GROUP_TO_TAXON_GROUP.values()) | {UNKNOWN_TAXON_GROUP}
    for g in groups:
        assert g.isascii() and len(g) <= TAXON_GROUP_FIELD_WIDTH, g
        assert encode_taxon_group(g).rstrip(b"\x00").decode("ascii") == g  # no truncation


def test_media_type_prefix_separates_image_and_audio_ranges(tmp_path):
    from mmdb.config import MEDIA_TYPE_AUDIO

    cat, _, taxon_index = _make_catalog_with_indexes(tmp_path)
    for ts in (100, 200, 300):
        cat.ingest_precomputed(MEDIA_TYPE_IMAGE, f"image/{ts}.jpg", 10, _vec(), {"taxon_group": "Aves"}, timestamp=ts)
    audio_vec = np.zeros(80, dtype=np.float32)
    audio_vec[0] = 1.0
    for ts in range(100, 110):
        cat.ingest_precomputed(MEDIA_TYPE_AUDIO, f"audio/{ts}.mp3", 10, audio_vec, {"taxon_group": "Aves"}, timestamp=ts)
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_IMAGE, "Aves")) == 3
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_AUDIO, "Aves")) == 10
    assert len(taxon_index.rids_for_taxon_group(MEDIA_TYPE_AUDIO, "Aves", ts_low=105)) == 5
