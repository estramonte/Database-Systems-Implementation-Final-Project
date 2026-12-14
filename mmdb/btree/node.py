"""B+ tree node <-> page encoding.

Every node is exactly one 4KB page. Keys are fixed-width byte strings
(see keys.py); leaf values are 6-byte RIDs; internal "values" are 4-byte
child page ids.

Header (7 bytes): node_type (u8: 0=internal, 1=leaf), num_keys (u16 BE),
next_leaf (u32 BE, 0 = none; leaf nodes only).

Leaf body:   [key_0 value_0] [key_1 value_1] ...
Internal body: [first_child] [key_0 child_1] [key_1 child_2] ...
    (num_keys keys, num_keys + 1 children; `first_child` is children[0])
"""

from dataclasses import dataclass, field

from mmdb.config import PAGE_SIZE

HEADER_SIZE = 7
RID_SIZE = 6
CHILD_SIZE = 4

LEAF = 1
INTERNAL = 0


@dataclass
class Node:
    is_leaf: bool
    keys: list[bytes] = field(default_factory=list)
    values: list[bytes] = field(default_factory=list)       # leaf only (RIDs)
    children: list[int] = field(default_factory=list)        # internal only (page ids)
    next_leaf: int = 0


def max_leaf_keys(key_size: int) -> int:
    return (PAGE_SIZE - HEADER_SIZE) // (key_size + RID_SIZE)


def max_internal_keys(key_size: int) -> int:
    return (PAGE_SIZE - HEADER_SIZE - CHILD_SIZE) // (key_size + CHILD_SIZE)


def encode(node: Node, key_size: int) -> bytearray:
    buf = bytearray(PAGE_SIZE)
    buf[0] = LEAF if node.is_leaf else INTERNAL
    buf[1:3] = len(node.keys).to_bytes(2, "big")
    buf[3:7] = node.next_leaf.to_bytes(4, "big")
    pos = HEADER_SIZE
    if node.is_leaf:
        for key, value in zip(node.keys, node.values):
            buf[pos:pos + key_size] = key
            pos += key_size
            buf[pos:pos + RID_SIZE] = value
            pos += RID_SIZE
    else:
        buf[pos:pos + CHILD_SIZE] = node.children[0].to_bytes(4, "big")
        pos += CHILD_SIZE
        for key, child in zip(node.keys, node.children[1:]):
            buf[pos:pos + key_size] = key
            pos += key_size
            buf[pos:pos + CHILD_SIZE] = child.to_bytes(4, "big")
            pos += CHILD_SIZE
    assert pos <= PAGE_SIZE, "node overflowed its page"
    return buf


def decode(buf: bytes, key_size: int) -> Node:
    is_leaf = buf[0] == LEAF
    num_keys = int.from_bytes(buf[1:3], "big")
    next_leaf = int.from_bytes(buf[3:7], "big")
    pos = HEADER_SIZE
    node = Node(is_leaf=is_leaf, next_leaf=next_leaf)
    if is_leaf:
        for _ in range(num_keys):
            node.keys.append(bytes(buf[pos:pos + key_size]))
            pos += key_size
            node.values.append(bytes(buf[pos:pos + RID_SIZE]))
            pos += RID_SIZE
    else:
        first_child = int.from_bytes(buf[pos:pos + CHILD_SIZE], "big")
        pos += CHILD_SIZE
        node.children.append(first_child)
        for _ in range(num_keys):
            node.keys.append(bytes(buf[pos:pos + key_size]))
            pos += key_size
            child = int.from_bytes(buf[pos:pos + CHILD_SIZE], "big")
            pos += CHILD_SIZE
            node.children.append(child)
    return node
