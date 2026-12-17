"""A disk-backed B+ tree: one node per 4KB page, through the shared buffer
pool. Supports insert, delete (no rebalancing -- see DECISIONS.md), point
search, and ascending range scan over the linked leaf chain.

Page 0 of the tree's file is reserved for metadata (currently just the
root page id); node pages start at page 1.
"""

import bisect

from mmdb.btree import node as node_mod
from mmdb.btree.node import Node
from mmdb.storage.buffer_pool import BufferPool


class BPlusTree:
    def __init__(self, buffer_pool: BufferPool, file_key: str, path: str, key_size: int,
                 max_leaf: int | None = None, max_internal: int | None = None):
        self.bp = buffer_pool
        self.file_key = file_key
        self.key_size = key_size
        # Real capacities are derived from the page size; tests may pass a
        # small override to force multi-level splits without millions of keys.
        self.max_leaf = max_leaf or node_mod.max_leaf_keys(key_size)
        self.max_internal = max_internal or node_mod.max_internal_keys(key_size)
        self.bp.register_file(file_key, path)
        if self.bp.num_pages(file_key) == 0:
            self.bp.allocate_page(file_key)  # page 0: header
            root_id = self._allocate_node(Node(is_leaf=True))
            self._set_root(root_id)

    # -- page <-> node plumbing -------------------------------------------
    def _allocate_node(self, n: Node) -> int:
        page_id = self.bp.allocate_page(self.file_key)
        self._write_node(page_id, n)
        return page_id

    def _read_node(self, page_id: int) -> Node:
        buf = self.bp.get_page(self.file_key, page_id)
        return node_mod.decode(buf, self.key_size)

    def _write_node(self, page_id: int, n: Node) -> None:
        buf = self.bp.get_page(self.file_key, page_id, for_write=True)
        buf[:] = node_mod.encode(n, self.key_size)

    def _get_root(self) -> int:
        buf = self.bp.get_page(self.file_key, 0)
        return int.from_bytes(buf[0:4], "big")

    def _set_root(self, page_id: int) -> None:
        buf = self.bp.get_page(self.file_key, 0, for_write=True)
        buf[0:4] = page_id.to_bytes(4, "big")

    def _find_leaf(self, key: bytes) -> tuple[int, Node, list[int]]:
        """Descend from the root to the leaf that should contain `key`.
        Returns (leaf_page_id, leaf_node, internal_page_ids_visited)."""
        path = []
        page_id = self._get_root()
        n = self._read_node(page_id)
        while not n.is_leaf:
            path.append(page_id)
            i = bisect.bisect_right(n.keys, key)
            page_id = n.children[i]
            n = self._read_node(page_id)
        return page_id, n, path

    # -- search -------------------------------------------------------------
    def search(self, key: bytes) -> list[bytes]:
        """All values stored under an exact key (usually 0 or 1 entries,
        but duplicate keys -- e.g. two objects sharing a (media_type, taxon_group,
        timestamp) -- are supported)."""
        _, leaf, _ = self._find_leaf(key)
        lo = bisect.bisect_left(leaf.keys, key)
        hi = bisect.bisect_right(leaf.keys, key)
        return leaf.values[lo:hi]

    def range_scan(self, low: bytes | None = None, high: bytes | None = None,
                    low_inclusive: bool = True, high_inclusive: bool = True):
        """Yield (key, value) in ascending key order over [low, high]."""
        if low is None:
            page_id = self._get_root()
            n = self._read_node(page_id)
            while not n.is_leaf:
                page_id = n.children[0]
                n = self._read_node(page_id)
            start_idx = 0
        else:
            _, n, _ = self._find_leaf(low)
            start_idx = bisect.bisect_left(n.keys, low) if low_inclusive else bisect.bisect_right(n.keys, low)

        while True:
            for i in range(start_idx, len(n.keys)):
                k = n.keys[i]
                if high is not None and ((high_inclusive and k > high) or (not high_inclusive and k >= high)):
                    return
                yield k, n.values[i]
            if n.next_leaf == 0:
                return
            n = self._read_node(n.next_leaf)
            start_idx = 0

    # -- insert ---------------------------------------------------------------
    def insert(self, key: bytes, value: bytes) -> None:
        leaf_page_id, leaf, path = self._find_leaf(key)
        idx = bisect.bisect_right(leaf.keys, key)
        leaf.keys.insert(idx, key)
        leaf.values.insert(idx, value)

        if len(leaf.keys) <= self.max_leaf:
            self._write_node(leaf_page_id, leaf)
            return

        mid = (len(leaf.keys) + 1) // 2
        right = Node(is_leaf=True, keys=leaf.keys[mid:], values=leaf.values[mid:], next_leaf=leaf.next_leaf)
        left = Node(is_leaf=True, keys=leaf.keys[:mid], values=leaf.values[:mid])
        right_page_id = self._allocate_node(right)
        left.next_leaf = right_page_id
        self._write_node(leaf_page_id, left)

        self._insert_into_parent(path, leaf_page_id, right.keys[0], right_page_id)

    def _insert_into_parent(self, path: list[int], left_page_id: int, sep_key: bytes, right_page_id: int) -> None:
        if not path:
            new_root = Node(is_leaf=False, keys=[sep_key], children=[left_page_id, right_page_id])
            self._set_root(self._allocate_node(new_root))
            return

        parent_page_id = path[-1]
        parent = self._read_node(parent_page_id)
        i = parent.children.index(left_page_id)
        parent.keys.insert(i, sep_key)
        parent.children.insert(i + 1, right_page_id)

        if len(parent.keys) <= self.max_internal:
            self._write_node(parent_page_id, parent)
            return

        mid = len(parent.keys) // 2
        up_key = parent.keys[mid]
        left = Node(is_leaf=False, keys=parent.keys[:mid], children=parent.children[:mid + 1])
        right = Node(is_leaf=False, keys=parent.keys[mid + 1:], children=parent.children[mid + 1:])
        right_page_id2 = self._allocate_node(right)
        self._write_node(parent_page_id, left)

        self._insert_into_parent(path[:-1], parent_page_id, up_key, right_page_id2)

    # -- delete ---------------------------------------------------------------
    def delete(self, key: bytes, value: bytes) -> bool:
        """Remove one (key, value) entry. Underflowing leaves/internal
        nodes are left in place rather than merged or redistributed -- see
        DECISIONS.md ("B+ tree deletion: no rebalancing")."""
        leaf_page_id, leaf, _ = self._find_leaf(key)
        for i in range(len(leaf.keys)):
            if leaf.keys[i] == key and leaf.values[i] == value:
                del leaf.keys[i]
                del leaf.values[i]
                self._write_node(leaf_page_id, leaf)
                return True
        return False
