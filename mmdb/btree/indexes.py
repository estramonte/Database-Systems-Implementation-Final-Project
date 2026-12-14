"""Catalog-aware wrappers around the generic BPlusTree: each implements the
`on_insert(record, rid)` / `on_delete(record, rid)` hook interface that
`Catalog.register_index` calls, plus the lookup/range methods the query
executor uses.
"""

from mmdb.btree.btree import BPlusTree
from mmdb.btree.keys import camera_prefix_range, encode_camera_timestamp, encode_object_id
from mmdb.storage.catalog_record import CatalogRecord
from mmdb.storage.rid import RID


class ObjectIdIndex:
    """Unique index: object_id -> RID."""

    def __init__(self, tree: BPlusTree):
        self.tree = tree

    def on_insert(self, rec: CatalogRecord, rid: RID) -> None:
        self.tree.insert(encode_object_id(rec.object_id), rid.encode())

    def on_delete(self, rec: CatalogRecord, rid: RID) -> None:
        self.tree.delete(encode_object_id(rec.object_id), rid.encode())

    def lookup(self, object_id: int) -> RID | None:
        values = self.tree.search(encode_object_id(object_id))
        return RID.decode(values[0]) if values else None


class CameraTimestampIndex:
    """Composite index: (camera, timestamp) -> RID. Only records that have
    a `camera` metadata field are indexed (audio records don't)."""

    def __init__(self, tree: BPlusTree):
        self.tree = tree

    def on_insert(self, rec: CatalogRecord, rid: RID) -> None:
        camera = rec.metadata.get("camera")
        if camera is not None:
            self.tree.insert(encode_camera_timestamp(camera, rec.timestamp), rid.encode())

    def on_delete(self, rec: CatalogRecord, rid: RID) -> None:
        camera = rec.metadata.get("camera")
        if camera is not None:
            self.tree.delete(encode_camera_timestamp(camera, rec.timestamp), rid.encode())

    def rids_for_camera(self, camera: str, ts_low: int | None = None, ts_high: int | None = None,
                         low_inclusive: bool = True, high_inclusive: bool = True) -> list[RID]:
        """All RIDs for one camera, optionally restricted to a timestamp
        range. This is the composite index's "indexed lookup" plan."""
        prefix_low, prefix_high = camera_prefix_range(camera)
        low = encode_camera_timestamp(camera, ts_low) if ts_low is not None else prefix_low
        high = encode_camera_timestamp(camera, ts_high) if ts_high is not None else prefix_high
        return [RID.decode(v) for _, v in self.tree.range_scan(low, high, low_inclusive, high_inclusive)]
