# json - Conversion between `Value` (tape view) and `OwnedValue` (tree).
#
# The owned tree itself lives in `node.mojo`; this module owns the
# translation in both directions plus the JSON-Pointer mutation walk:
#
#   Document tape --(_view_to_owned)--> OwnedValue
#   OwnedValue    --(_owned_to_tape)--> Document tape
#   raw JSON      --(_parse_owned_value)--> OwnedValue
#   OwnedValue    --(_owned_to_json)--> raw JSON
#
# Each conversion is O(N) in the subtree, so callers must not run one
# per mutation. `Value` keeps the owned tree live across mutations and
# converts at most once, on the first write to a tape-backed value --
# doing it per mutation is what previously made building a tree O(N^2).

from std.collections import List
from std.memory import bitcast

from .node import (
    OwnedValue,
    OWNED_NULL,
    OWNED_BOOL,
    OWNED_INT,
    OWNED_UINT,
    OWNED_FLOAT,
    OWNED_STRING,
    OWNED_ARRAY,
    OWNED_OBJECT,
)
from .value import Value
from ..writer import JsonWriter
from ..document import (
    Document,
    TAPE_TAG_NULL,
    TAPE_TAG_BOOL,
    TAPE_TAG_INT,
    TAPE_TAG_INT_POOL,
    TAPE_TAG_UINT,
    TAPE_TAG_FLOAT,
    TAPE_TAG_STRING,
    TAPE_TAG_STRING_OWNED,
    TAPE_TAG_STRING_ARENA,
    TAPE_TAG_ARRAY,
    TAPE_TAG_OBJECT,
)


# ---------------------------------------------------------------------------
# Value <-> OwnedValue conversion
# ---------------------------------------------------------------------------


def _value_to_owned(v: Value) raises -> OwnedValue:
    """Convert a `Value` to an `OwnedValue` tree."""
    if not v._is_view():
        return v._owned.copy()
    return _view_to_owned(v._doc.value()[], v._tape_idx)


def _view_to_owned(d: Document, tape_idx: Int) raises -> OwnedValue:
    """Walk a tape entry into a fresh `OwnedValue` tree."""
    var tag = d.get_tag(tape_idx)
    if tag == TAPE_TAG_NULL:
        return OwnedValue.make_null()
    if tag == TAPE_TAG_BOOL:
        return OwnedValue.make_bool(d.get_bool(tape_idx))
    if tag == TAPE_TAG_INT or tag == TAPE_TAG_INT_POOL:
        return OwnedValue.make_int(d.get_int(tape_idx))
    if tag == TAPE_TAG_UINT:
        return OwnedValue.make_uint(d.get_uint(tape_idx))
    if tag == TAPE_TAG_FLOAT:
        return OwnedValue.make_float(d.get_float(tape_idx))
    if (
        tag == TAPE_TAG_STRING
        or tag == TAPE_TAG_STRING_OWNED
        or tag == TAPE_TAG_STRING_ARENA
    ):
        return OwnedValue.make_string(d.get_string(tape_idx))
    if tag == TAPE_TAG_ARRAY:
        var count = d.get_count(tape_idx)
        var child_start = d.get_child_start(tape_idx)
        var items = List[OwnedValue](capacity=count)
        for i in range(count):
            items.append(_view_to_owned(d, child_start + i))
        return OwnedValue.make_array(items^)
    if tag == TAPE_TAG_OBJECT:
        var pair_count = d.get_count(tape_idx)
        var child_start = d.get_child_start(tape_idx)
        var keys = List[String](capacity=pair_count)
        var values = List[OwnedValue](capacity=pair_count)
        for i in range(pair_count):
            keys.append(d.get_key(child_start + 2 * i))
            values.append(_view_to_owned(d, child_start + 2 * i + 1))
        return OwnedValue.make_object(keys^, values^)
    raise Error("Unknown tape tag in _view_to_owned: " + String(Int(tag)))


# ---------------------------------------------------------------------------
# OwnedValue serialization
# ---------------------------------------------------------------------------


def _owned_to_json(o: OwnedValue) -> String:
    """Serialize an `OwnedValue` tree to JSON."""
    var w = JsonWriter(capacity=_estimate_owned_bytes(o))
    _write_owned(w, o)
    return w^.finish_string()


def _estimate_owned_bytes(o: OwnedValue) -> Int:
    """Rough output size, to size the writer once.

    A shallow walk: exact for scalars, and for containers it sums child
    estimates rather than guessing a constant, since a hand-built tree
    has no input string to measure against. `ensure` covers any
    shortfall from escaping.
    """
    if o.kind == OWNED_NULL:
        return 4
    if o.kind == OWNED_BOOL:
        return 5
    if o.kind == OWNED_INT or o.kind == OWNED_UINT:
        return 20
    if o.kind == OWNED_FLOAT:
        return 24
    if o.kind == OWNED_STRING:
        return o.str_val.byte_length() + 2
    if o.kind == OWNED_ARRAY:
        var n = 2
        for i in range(len(o.array_val)):
            n += _estimate_owned_bytes(o.array_val[i]) + 1
        return n
    if o.kind == OWNED_OBJECT:
        var n = 2
        for i in range(len(o.object_keys)):
            n += o.object_keys[i].byte_length() + 4
            n += _estimate_owned_bytes(o.object_values[i]) + 1
        return n
    return 4


def _owned_member_order(keys: List[String]) -> List[Int]:
    """Positions of an object's members ordered by key.

    Only reached when sorting was asked for, because the allocation it
    needs would otherwise cost a heap block per object emitted. An
    insertion sort keeps equal keys in the order they were added, so a
    repeated name still round-trips.
    """
    var order = List[Int](capacity=len(keys))
    for i in range(len(keys)):
        order.append(i)
    for i in range(1, len(keys)):
        var slot = order[i]
        var j = i - 1
        while j >= 0 and keys[order[j]] > keys[slot]:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = slot
    return order^


trait ArrayIndexMap:
    """Maps output positions `0 ..< length` to source element indices when
    writing arrays via `write_value`.

    Implement this trait to emit a reordered view of every array inside a
    `Value` directly into a `JsonWriter`, without allocating intermediate
    `Value` nodes or copying strings.
    """

    def map_index(self, out_index: Int, length: Int) -> Int:
        """Return the source index in `0 ..< length` for output slot `out_index`.
        """
        ...


struct _IdentityIndexMap(ArrayIndexMap, Copyable, Movable):
    def __init__(out self):
        pass

    @always_inline
    def map_index(self, out_index: Int, length: Int) -> Int:
        return out_index


def _write_owned[
    ascii_only: Bool = False,
    solidus: Bool = False,
    M: ArrayIndexMap = _IdentityIndexMap,
](
    mut w: JsonWriter,
    o: OwnedValue,
    sort_keys: Bool = False,
    mapper: M = _IdentityIndexMap(),
):
    """Walk an owned tree into `w`, copying each leaf's bytes once."""
    if o.kind == OWNED_NULL:
        w.write_null()
        return
    if o.kind == OWNED_BOOL:
        w.write_bool(o.bool_val)
        return
    if o.kind == OWNED_INT:
        w.write_int(o.int_val)
        return
    if o.kind == OWNED_UINT:
        w.write_uint(bitcast[DType.uint64](o.int_val))
        return
    if o.kind == OWNED_FLOAT:
        w.write_float(o.float_val)
        return
    if o.kind == OWNED_STRING:
        w.write_string[ascii_only, solidus](o.str_val)
        return
    if o.kind == OWNED_ARRAY:
        var count = len(o.array_val)
        w.open_container(UInt8(0x5B))
        for i in range(count):
            w.next_child(i == 0)
            var src = mapper.map_index(i, count)
            _write_owned[ascii_only, solidus, M](
                w, o.array_val[src], sort_keys, mapper
            )
        w.close_container(UInt8(0x5D), count == 0)
        return
    if o.kind == OWNED_OBJECT:
        var pair_count = len(o.object_keys)
        w.open_container(UInt8(0x7B))
        if sort_keys and pair_count > 1:
            var order = _owned_member_order(o.object_keys)
            for i in range(pair_count):
                var slot = order[i]
                w.next_child(i == 0)
                w.write_string[ascii_only, solidus](o.object_keys[slot])
                w.colon()
                _write_owned[ascii_only, solidus, M](
                    w, o.object_values[slot], sort_keys, mapper
                )
        else:
            for i in range(pair_count):
                w.next_child(i == 0)
                w.write_string[ascii_only, solidus](o.object_keys[i])
                w.colon()
                _write_owned[ascii_only, solidus, M](
                    w, o.object_values[i], sort_keys, mapper
                )
        w.close_container(UInt8(0x7D), pair_count == 0)
        return
    w.write_null()


# ---------------------------------------------------------------------------
# OwnedValue navigation (used for nested mutation via JSON Pointer)
# ---------------------------------------------------------------------------


def _set_at_pointer(
    mut tree: OwnedValue,
    tokens: List[String],
    idx: Int,
    var new_val: OwnedValue,
) raises:
    """Recursively set the value at the path `tokens[idx:]` in `tree`."""
    if idx == len(tokens):
        # Replace the entire tree -- caller guarantees this branch is
        # only reached at the top level.
        tree = new_val^
        return

    var token = tokens[idx]

    if tree.kind == OWNED_OBJECT:
        var key_pos = -1
        for i in range(len(tree.object_keys)):
            if tree.object_keys[i] == token:
                key_pos = i
                break
        if idx == len(tokens) - 1:
            if key_pos >= 0:
                tree.object_values[key_pos] = new_val^
            else:
                tree.object_keys.append(token)
                tree.object_values.append(new_val^)
        else:
            if key_pos < 0:
                raise Error("Path does not exist in object: /" + token)
            _set_at_pointer(
                tree.object_values[key_pos], tokens, idx + 1, new_val^
            )
        return

    if tree.kind == OWNED_ARRAY:
        var index: Int
        try:
            index = atol(token)
        except:
            raise Error("Array index must be a number: " + token)
        if index < 0 or index >= len(tree.array_val):
            raise Error("Array index out of bounds: " + token)
        if idx == len(tokens) - 1:
            tree.array_val[index] = new_val^
        else:
            _set_at_pointer(tree.array_val[index], tokens, idx + 1, new_val^)
        return

    raise Error(
        "Cannot navigate into primitive value with pointer token: /" + token
    )
