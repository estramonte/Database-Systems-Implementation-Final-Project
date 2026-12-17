"""Catalog-aware wrappers around the generic BPlusTree: each implements the
`on_insert(record, rid)` / `on_delete(record, rid)` hook interface that
`Catalog.register_index` calls, plus the lookup/range methods the query
executor uses.
"""

from mmdb.btree.btree import BPlusTree
from mmdb.btree.keys import encode_object_id, encode_taxon_group_timestamp, taxon_group_prefix_range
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


class TaxonGroupTimestampIndex:
    """Composite index: (media_type, taxon_group, timestamp) -> RID. Every
    record with a `taxon_group` metadata field is indexed, images and audio
    alike, but the leading media-type byte gives each media type its own
    key range: a lookup for one media type never reads the other's
    entries."""

    def __init__(self, tree: BPlusTree):
        self.tree = tree

    def on_insert(self, rec: CatalogRecord, rid: RID) -> None:
        taxon_group = rec.metadata.get("taxon_group")
        if taxon_group is not None:
            self.tree.insert(encode_taxon_group_timestamp(rec.media_type, taxon_group, rec.timestamp), rid.encode())

    def on_delete(self, rec: CatalogRecord, rid: RID) -> None:
        taxon_group = rec.metadata.get("taxon_group")
        if taxon_group is not None:
            self.tree.delete(encode_taxon_group_timestamp(rec.media_type, taxon_group, rec.timestamp), rid.encode())

    def rids_for_taxon_group(self, media_type: int, taxon_group: str, ts_low: int | None = None, ts_high: int | None = None,
                         low_inclusive: bool = True, high_inclusive: bool = True) -> list[RID]:
        """All RIDs for one (media_type, taxon_group), optionally restricted
        to a timestamp range. This is the composite index's "indexed lookup" plan."""
        prefix_low, prefix_high = taxon_group_prefix_range(media_type, taxon_group)
        low = encode_taxon_group_timestamp(media_type, taxon_group, ts_low) if ts_low is not None else prefix_low
        high = encode_taxon_group_timestamp(media_type, taxon_group, ts_high) if ts_high is not None else prefix_high
        return [RID.decode(v) for _, v in self.tree.range_scan(low, high, low_inclusive, high_inclusive)]
