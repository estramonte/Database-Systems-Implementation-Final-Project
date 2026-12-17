import os

import numpy as np
import pytest

from mmdb.config import MEDIA_TYPE_IMAGE, PAGE_SIZE
from mmdb.storage import page
from mmdb.storage.buffer_pool import BufferPool
from mmdb.storage.catalog_record import CatalogRecord
from mmdb.storage.heap_file import HeapFile
from mmdb.storage.rid import RID
from mmdb.storage.vector_store import VectorStore
from mmdb.catalog import Catalog


# -- slotted page --------------------------------------------------------

def test_page_insert_and_get_round_trip():
    buf = bytearray(PAGE_SIZE)
    page.init_page(buf)
    s0 = page.insert_record(buf, b"hello")
    s1 = page.insert_record(buf, b"world!!")
    assert page.get_record(buf, s0) == b"hello"
    assert page.get_record(buf, s1) == b"world!!"
    assert page.num_slots(buf) == 2


def test_page_delete_tombstones():
    buf = bytearray(PAGE_SIZE)
    page.init_page(buf)
    s0 = page.insert_record(buf, b"hello")
    page.delete_record(buf, s0)
    assert page.get_record(buf, s0) is None


def test_page_patch_bytes_in_place():
    buf = bytearray(PAGE_SIZE)
    page.init_page(buf)
    s0 = page.insert_record(buf, b"\x00abc")
    page.patch_record_bytes(buf, s0, 0, b"\x01")
    assert page.get_record(buf, s0) == b"\x01abc"


def test_page_fills_up_and_rejects_oversized_insert():
    buf = bytearray(PAGE_SIZE)
    page.init_page(buf)
    record = b"x" * 100
    count = 0
    while page.can_fit(buf, len(record)):
        page.insert_record(buf, record)
        count += 1
    assert count > 0
    with pytest.raises(ValueError):
        page.insert_record(buf, record)


def test_iter_records_skips_tombstones():
    buf = bytearray(PAGE_SIZE)
    page.init_page(buf)
    s0 = page.insert_record(buf, b"a")
    s1 = page.insert_record(buf, b"b")
    page.delete_record(buf, s0)
    live = list(page.iter_records(buf))
    assert live == [(s1, b"b")]


# -- buffer pool ----------------------------------------------------------

def test_buffer_pool_hit_and_miss_counts(tmp_path):
    bp = BufferPool(capacity=10)
    bp.register_file("f", str(tmp_path / "f.dat"))
    pid = bp.allocate_page("f")
    bp.get_page("f", pid)  # miss (first touch)
    bp.get_page("f", pid)  # hit
    bp.get_page("f", pid)  # hit
    assert bp.logical_requests == 3
    assert bp.physical_reads == 1
    assert bp.hits == 2


def test_buffer_pool_write_back_on_eviction(tmp_path):
    bp = BufferPool(capacity=1)
    bp.register_file("f", str(tmp_path / "f.dat"))
    p0 = bp.allocate_page("f")
    p1 = bp.allocate_page("f")
    buf = bp.get_page("f", p0, for_write=True)
    buf[0:5] = b"dirty"
    bp.get_page("f", p1)  # evicts p0, must write it back first
    bp.clear()
    reread = bp.get_page("f", p0)
    assert bytes(reread[0:5]) == b"dirty"


def test_buffer_pool_clear_resets_cache_not_data(tmp_path):
    bp = BufferPool(capacity=10)
    bp.register_file("f", str(tmp_path / "f.dat"))
    pid = bp.allocate_page("f")
    buf = bp.get_page("f", pid, for_write=True)
    buf[0:4] = b"abcd"
    bp.clear()
    bp.reset_stats()
    reread = bp.get_page("f", pid)
    assert bytes(reread[0:4]) == b"abcd"
    assert bp.physical_reads == 1  # cold after clear()


# -- heap file ------------------------------------------------------------

def test_heap_file_insert_get_round_trip(tmp_path):
    bp = BufferPool(capacity=10)
    heap = HeapFile(bp, "heap", str(tmp_path / "heap.dat"))
    rid = heap.insert(b"payload-1")
    assert heap.get(rid) == b"payload-1"


def test_heap_file_spans_multiple_pages(tmp_path):
    bp = BufferPool(capacity=100)
    heap = HeapFile(bp, "heap", str(tmp_path / "heap.dat"))
    record = os.urandom(200)
    rids = [heap.insert(record + i.to_bytes(2, "big")) for i in range(100)]
    assert bp.num_pages("heap") > 1
    for i, rid in enumerate(rids):
        assert heap.get(rid) == record + i.to_bytes(2, "big")


def test_heap_file_reopen_preserves_data(tmp_path):
    path = str(tmp_path / "heap.dat")
    bp1 = BufferPool(capacity=10)
    heap1 = HeapFile(bp1, "heap", path)
    rid = heap1.insert(b"persisted")
    bp1.close()

    bp2 = BufferPool(capacity=10)
    heap2 = HeapFile(bp2, "heap", path)
    assert heap2.get(rid) == b"persisted"


# -- catalog record ---------------------------------------------------------

def test_catalog_record_round_trip():
    rec = CatalogRecord(
        object_id=513,
        media_type=MEDIA_TYPE_IMAGE,
        physical_location="image/0001.png",
        size=12345,
        timestamp=1750000000,
        vector_slot=42,
        metadata={"taxon_group": "Aves", "species": "Rock Pigeon", "lat": 33.57072, "lng": -117.59559, "width": 240, "height": 180},
    )
    raw = rec.serialize()
    back = CatalogRecord.deserialize(raw)
    assert back == rec


def test_catalog_record_negative_vector_slot_and_flags():
    rec = CatalogRecord(
        object_id=1,
        media_type=MEDIA_TYPE_IMAGE,
        physical_location="image/x.png",
        size=1,
        timestamp=0,
        vector_slot=-1,
        metadata={},
        deleted=True,
        is_synthetic=True,
    )
    back = CatalogRecord.deserialize(rec.serialize())
    assert back.vector_slot == -1
    assert back.deleted is True
    assert back.is_synthetic is True


# -- vector store -----------------------------------------------------------

def test_vector_store_append_and_read(tmp_path):
    vs = VectorStore(str(tmp_path / "v.vec"), dim=4)
    v0 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    v1 = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    r0 = vs.append(v0)
    r1 = vs.append(v1)
    assert r0 == 0 and r1 == 1
    assert np.allclose(vs.get(0), v0)
    assert np.allclose(vs.get(1), v1)
    assert vs.count == 2


# -- catalog (integration) ---------------------------------------------------

def _make_catalog(tmp_path) -> Catalog:
    bp = BufferPool(capacity=200)
    return Catalog(
        bp,
        catalog_path=str(tmp_path / "catalog.heap"),
        image_vec_path=str(tmp_path / "image.vec"),
        audio_vec_path=str(tmp_path / "audio.vec"),
    )


def test_catalog_ingest_precomputed_and_get(tmp_path):
    cat = _make_catalog(tmp_path)
    vec = np.ones(512, dtype=np.float32) / np.sqrt(512)
    oid = cat.ingest_precomputed(
        MEDIA_TYPE_IMAGE, "image/a.png", 100, vec, {"taxon_group": "Insecta", "species": "Monarch"}, timestamp=1000,
    )
    result = cat.get(oid)
    assert result["physical_location"] == "image/a.png"
    assert result["taxon_group"] == "Insecta"
    assert result["media_type"] == "image"
    assert cat.value_counts["taxon_group"]["Insecta"] == 1


def test_catalog_delete_marks_tombstone_and_updates_counts(tmp_path):
    cat = _make_catalog(tmp_path)
    vec = np.ones(512, dtype=np.float32) / np.sqrt(512)
    oid = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/a.png", 100, vec, {"taxon_group": "Insecta"}, timestamp=1000)
    assert cat.delete(oid) is True
    assert cat.get(oid) is None
    assert cat.value_counts["taxon_group"]["Insecta"] == 0
    assert cat.delete(oid) is False  # already deleted


def test_catalog_reopen_rebuilds_next_object_id_and_counts(tmp_path):
    cat = _make_catalog(tmp_path)
    vec = np.ones(512, dtype=np.float32) / np.sqrt(512)
    oid0 = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/a.png", 100, vec, {"taxon_group": "Insecta"}, timestamp=1000)
    oid1 = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/b.png", 100, vec, {"taxon_group": "Aves"}, timestamp=1001)
    cat.delete(oid0)
    cat.close()

    bp2 = BufferPool(capacity=200)
    cat2 = Catalog(
        bp2,
        catalog_path=str(tmp_path / "catalog.heap"),
        image_vec_path=str(tmp_path / "image.vec"),
        audio_vec_path=str(tmp_path / "audio.vec"),
    )
    assert cat2.get(oid0) is None
    assert cat2.get(oid1)["taxon_group"] == "Aves"
    assert cat2._next_object_id == oid1 + 1
    assert cat2.value_counts["taxon_group"]["Insecta"] == 0
    assert cat2.value_counts["taxon_group"]["Aves"] == 1


def test_catalog_scan_live_excludes_deleted(tmp_path):
    cat = _make_catalog(tmp_path)
    vec = np.ones(512, dtype=np.float32) / np.sqrt(512)
    oid0 = cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/a.png", 100, vec, {}, timestamp=1000)
    cat.ingest_precomputed(MEDIA_TYPE_IMAGE, "image/b.png", 100, vec, {}, timestamp=1001)
    cat.delete(oid0)
    live_ids = {r.object_id for r in cat.scan_live()}
    assert oid0 not in live_ids
    assert len(live_ids) == 1
