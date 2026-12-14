import random

import pytest

from mmdb.btree.btree import BPlusTree
from mmdb.btree.keys import encode_object_id
from mmdb.storage.buffer_pool import BufferPool
from mmdb.storage.rid import RID


def _make_tree(tmp_path, name="t", max_leaf=None, max_internal=None) -> BPlusTree:
    bp = BufferPool(capacity=4000)
    return BPlusTree(bp, name, str(tmp_path / f"{name}.btree"), key_size=8,
                      max_leaf=max_leaf, max_internal=max_internal)


def _val(i: int) -> bytes:
    return RID(i, i % 100).encode()


def test_insert_and_search_small(tmp_path):
    tree = _make_tree(tmp_path)
    for i in [5, 1, 9, 3, 7]:
        tree.insert(encode_object_id(i), _val(i))
    for i in [5, 1, 9, 3, 7]:
        assert tree.search(encode_object_id(i)) == [_val(i)]
    assert tree.search(encode_object_id(42)) == []


def test_range_scan_is_sorted(tmp_path):
    tree = _make_tree(tmp_path)
    keys = list(range(100))
    random.Random(1).shuffle(keys)
    for i in keys:
        tree.insert(encode_object_id(i), _val(i))
    scanned = [k for k, _ in tree.range_scan()]
    assert scanned == sorted(scanned)
    assert [tree_key for tree_key in scanned] == [encode_object_id(i) for i in range(100)]


def test_range_scan_bounds_inclusive_exclusive(tmp_path):
    tree = _make_tree(tmp_path)
    for i in range(20):
        tree.insert(encode_object_id(i), _val(i))
    lo, hi = encode_object_id(5), encode_object_id(10)
    inclusive = [i for i in range(20) if 5 <= i <= 10]
    exclusive = [i for i in range(20) if 5 < i < 10]
    got_incl = [int.from_bytes(k, "big") for k, _ in tree.range_scan(lo, hi, True, True)]
    got_excl = [int.from_bytes(k, "big") for k, _ in tree.range_scan(lo, hi, False, False)]
    assert got_incl == inclusive
    assert got_excl == exclusive


def test_delete_removes_key(tmp_path):
    tree = _make_tree(tmp_path)
    for i in range(10):
        tree.insert(encode_object_id(i), _val(i))
    assert tree.delete(encode_object_id(5), _val(5)) is True
    assert tree.search(encode_object_id(5)) == []
    assert tree.delete(encode_object_id(5), _val(5)) is False
    remaining = sorted(int.from_bytes(k, "big") for k, _ in tree.range_scan())
    assert remaining == [i for i in range(10) if i != 5]


def test_duplicate_keys_both_retrievable(tmp_path):
    tree = _make_tree(tmp_path)
    key = encode_object_id(7)
    tree.insert(key, _val(1))
    tree.insert(key, _val(2))
    assert sorted(tree.search(key)) == sorted([_val(1), _val(2)])
    tree.delete(key, _val(1))
    assert tree.search(key) == [_val(2)]


def test_forces_multilevel_split_matches_reference_list(tmp_path):
    """Small forced capacities so a few hundred keys produce a 3+ level
    tree, checked against a plain sorted Python list."""
    tree = _make_tree(tmp_path, max_leaf=4, max_internal=4)
    n = 600
    keys = list(range(n))
    rng = random.Random(42)
    rng.shuffle(keys)

    reference = set()
    for i in keys:
        tree.insert(encode_object_id(i), _val(i))
        reference.add(i)

    scanned = [int.from_bytes(k, "big") for k, _ in tree.range_scan()]
    assert scanned == sorted(reference)
    for i in rng.sample(keys, 50):
        assert tree.search(encode_object_id(i)) == [_val(i)]

    to_delete = rng.sample(keys, 200)
    for i in to_delete:
        assert tree.delete(encode_object_id(i), _val(i)) is True
        reference.discard(i)

    scanned = [int.from_bytes(k, "big") for k, _ in tree.range_scan()]
    assert scanned == sorted(reference)
    for i in to_delete:
        assert tree.search(encode_object_id(i)) == []


def test_randomized_against_sorted_list_reference(tmp_path):
    tree = _make_tree(tmp_path, max_leaf=6, max_internal=6)
    rng = random.Random(7)
    reference: dict[int, bytes] = {}
    universe = list(range(2000))
    rng.shuffle(universe)

    for i in universe:
        tree.insert(encode_object_id(i), _val(i))
        reference[i] = _val(i)

    for _ in range(500):
        op = rng.choice(["search", "delete", "range"])
        if op == "search" and reference:
            k = rng.choice(list(reference.keys()))
            assert tree.search(encode_object_id(k)) == [reference[k]]
        elif op == "delete" and reference:
            k = rng.choice(list(reference.keys()))
            v = reference.pop(k)
            assert tree.delete(encode_object_id(k), v) is True
        elif op == "range" and reference:
            keys_sorted = sorted(reference.keys())
            lo_i, hi_i = sorted(rng.sample(range(len(keys_sorted)), 2))
            lo, hi = keys_sorted[lo_i], keys_sorted[hi_i]
            expected = [k for k in keys_sorted if lo <= k <= hi]
            got = [int.from_bytes(k, "big") for k, _ in
                   tree.range_scan(encode_object_id(lo), encode_object_id(hi))]
            assert got == expected

    final_scan = [int.from_bytes(k, "big") for k, _ in tree.range_scan()]
    assert final_scan == sorted(reference.keys())


def test_persist_and_reload(tmp_path):
    path = str(tmp_path / "p.btree")
    bp1 = BufferPool(capacity=200)
    tree1 = BPlusTree(bp1, "p", path, key_size=8, max_leaf=4, max_internal=4)
    for i in range(300):
        tree1.insert(encode_object_id(i), _val(i))
    bp1.close()

    bp2 = BufferPool(capacity=200)
    tree2 = BPlusTree(bp2, "p", path, key_size=8, max_leaf=4, max_internal=4)
    scanned = [int.from_bytes(k, "big") for k, _ in tree2.range_scan()]
    assert scanned == list(range(300))
    assert tree2.search(encode_object_id(150)) == [_val(150)]
