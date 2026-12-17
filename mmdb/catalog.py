"""Ties the heap file, per-media-type vector stores and embedders together
into the single object the rest of the system (ingestion, query execution)
talks to.

The catalog also keeps small in-memory bookkeeping -- an object_id -> RID
map and per-field value counts -- rebuilt by a one-time scan on open. This
is a *session cache*, not a database index: it is never used by the query
planner's "indexed lookup" plan (that's the B+ tree, wired in via
`register_index`), only to assign object ids and to give the planner cheap
selectivity estimates.
"""

import os
from collections import Counter, defaultdict

import numpy as np

from mmdb.config import AUDIO_EMBEDDING_DIM, IMAGE_EMBEDDING_DIM, MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE
from mmdb.embeddings.audio_embedder import AudioEmbedder
from mmdb.embeddings.image_embedder import ImageEmbedder
from mmdb.storage.buffer_pool import BufferPool
from mmdb.storage.catalog_record import CatalogRecord
from mmdb.storage.heap_file import HeapFile
from mmdb.storage.rid import RID
from mmdb.storage.vector_store import VectorStore


def record_to_dict(rec: CatalogRecord) -> dict:
    media_type_name = "image" if rec.media_type == MEDIA_TYPE_IMAGE else "audio"
    out = {
        "object_id": rec.object_id,
        "media_type": media_type_name,
        "physical_location": rec.physical_location,
        "size": rec.size,
        "timestamp": rec.timestamp,
        "vector_slot": rec.vector_slot,
        "is_synthetic": rec.is_synthetic,
    }
    out.update(rec.metadata)
    return out


class Catalog:
    def __init__(
        self,
        buffer_pool: BufferPool,
        catalog_path: str,
        image_vec_path: str,
        audio_vec_path: str,
        image_embedder: ImageEmbedder | None = None,
        audio_embedder: AudioEmbedder | None = None,
    ):
        self.bp = buffer_pool
        self.heap = HeapFile(buffer_pool, "catalog", catalog_path)
        self.vector_stores = {
            MEDIA_TYPE_IMAGE: VectorStore(image_vec_path, dim=IMAGE_EMBEDDING_DIM),
            MEDIA_TYPE_AUDIO: VectorStore(audio_vec_path, dim=AUDIO_EMBEDDING_DIM),
        }
        self._image_embedder = image_embedder
        self._audio_embedder = audio_embedder
        self.indexes = []  # hook objects: on_insert(record, rid), on_delete(record, rid)

        self._object_locations: dict[int, RID] = {}
        self.value_counts: dict[str, Counter] = defaultdict(Counter)
        # Same counts, split by media type ("image"/"audio" -> field -> value
        # -> count), for the planner's per-media-type selectivity estimate.
        self.value_counts_by_media: dict[str, dict[str, Counter]] = {
            "image": defaultdict(Counter), "audio": defaultdict(Counter),
        }
        self._next_object_id = 0
        # vector_slot -> object_id / is-live, per media type; lets a vector
        # search result (a row index) be translated back into an object and
        # lets deleted objects' vectors be excluded without touching hnswlib.
        self.vector_slot_object_id: dict[int, list[int]] = {
            MEDIA_TYPE_IMAGE: [], MEDIA_TYPE_AUDIO: [],
        }
        self.vector_slot_live: dict[int, list[bool]] = {
            MEDIA_TYPE_IMAGE: [], MEDIA_TYPE_AUDIO: [],
        }
        self._rebuild_from_scan()

    @property
    def image_embedder(self) -> ImageEmbedder:
        if self._image_embedder is None:
            self._image_embedder = ImageEmbedder()
        return self._image_embedder

    @property
    def audio_embedder(self) -> AudioEmbedder:
        if self._audio_embedder is None:
            self._audio_embedder = AudioEmbedder()
        return self._audio_embedder

    def register_index(self, index) -> None:
        self.indexes.append(index)

    # -- bookkeeping ----------------------------------------------------
    def _rebuild_from_scan(self) -> None:
        for rid, raw in self.heap.scan():
            rec = CatalogRecord.deserialize(raw)
            self._object_locations[rec.object_id] = rid
            self._next_object_id = max(self._next_object_id, rec.object_id + 1)
            if not rec.deleted:
                self._count_record(rec, delta=1)
            if rec.vector_slot != -1:
                slots, live = self.vector_slot_object_id[rec.media_type], self.vector_slot_live[rec.media_type]
                assert len(slots) == rec.vector_slot, "vector slots must be assigned in scan order"
                slots.append(rec.object_id)
                live.append(not rec.deleted)

    def _count_record(self, rec: CatalogRecord, delta: int) -> None:
        media_type_name = "image" if rec.media_type == MEDIA_TYPE_IMAGE else "audio"
        self.value_counts["media_type"][media_type_name] += delta
        by_media = self.value_counts_by_media[media_type_name]
        for key, value in rec.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                self.value_counts[key][value] += delta
                by_media[key][value] += delta

    # -- ingestion --------------------------------------------------------
    def ingest_precomputed(
        self,
        media_type: int,
        physical_location: str,
        size: int,
        vector: np.ndarray | None,
        metadata: dict,
        timestamp: int,
        is_synthetic: bool = False,
    ) -> int:
        object_id = self._next_object_id
        self._next_object_id += 1
        vector_slot = -1
        if vector is not None:
            vector_slot = self.vector_stores[media_type].append(vector)
            self.vector_slot_object_id[media_type].append(object_id)
            self.vector_slot_live[media_type].append(True)
        rec = CatalogRecord(
            object_id=object_id,
            media_type=media_type,
            physical_location=physical_location,
            size=size,
            timestamp=timestamp,
            vector_slot=vector_slot,
            metadata=metadata,
            is_synthetic=is_synthetic,
        )
        rid = self.heap.insert(rec.serialize())
        self._object_locations[object_id] = rid
        self._count_record(rec, delta=1)
        for index in self.indexes:
            index.on_insert(rec, rid)
        return object_id

    def ingest_image(self, abs_path: str, physical_location: str, metadata: dict, timestamp: int) -> int:
        vector = self.image_embedder.embed(abs_path)
        size = os.path.getsize(abs_path)
        return self.ingest_precomputed(MEDIA_TYPE_IMAGE, physical_location, size, vector, metadata, timestamp)

    def ingest_audio(self, abs_path: str, physical_location: str, metadata: dict, timestamp: int) -> int:
        vector = self.audio_embedder.embed(abs_path)
        size = os.path.getsize(abs_path)
        return self.ingest_precomputed(MEDIA_TYPE_AUDIO, physical_location, size, vector, metadata, timestamp)

    # -- point access -------------------------------------------------------
    def get(self, object_id: int) -> dict | None:
        rid = self._object_locations.get(object_id)
        if rid is None:
            return None
        raw = self.heap.get(rid)
        if raw is None:
            return None
        rec = CatalogRecord.deserialize(raw)
        if rec.deleted:
            return None
        return record_to_dict(rec)

    def get_rid(self, object_id: int) -> RID | None:
        return self._object_locations.get(object_id)

    def delete(self, object_id: int) -> bool:
        rid = self._object_locations.get(object_id)
        if rid is None:
            return False
        raw = self.heap.get(rid)
        if raw is None:
            return False
        rec = CatalogRecord.deserialize(raw)
        if rec.deleted:
            return False
        self.heap.patch_bytes(rid, 9, b"\x01")
        self._count_record(rec, delta=-1)
        if rec.vector_slot != -1:
            self.vector_slot_live[rec.media_type][rec.vector_slot] = False
        for index in self.indexes:
            index.on_delete(rec, rid)
        return True

    # -- vector search support ------------------------------------------
    def vector_matrix(self, media_type: int) -> np.ndarray:
        return self.vector_stores[media_type].all_vectors()

    def live_vector_rows(self, media_type: int) -> np.ndarray:
        live = self.vector_slot_live[media_type]
        return np.nonzero(np.array(live, dtype=bool))[0] if live else np.empty(0, dtype=int)

    def object_id_for_vector_row(self, media_type: int, row: int) -> int:
        return self.vector_slot_object_id[media_type][row]

    # -- scans ------------------------------------------------------------
    def scan_live(self):
        """Yield a CatalogRecord for every live (non-deleted) record, in
        heap order. This is the physical-plan implementation of a full
        metadata scan; callers needing a flat dict use record_to_dict()."""
        for _, raw in self.heap.scan():
            rec = CatalogRecord.deserialize(raw)
            if not rec.deleted:
                yield rec

    def count(self) -> int:
        return sum(self.value_counts["media_type"].values())

    def close(self) -> None:
        for vs in self.vector_stores.values():
            vs.close()
        self.bp.close()
