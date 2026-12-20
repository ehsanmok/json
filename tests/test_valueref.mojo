# Tests for zero-copy Document span accessors, Value.string_span(),
# parse_document(), and zero-refcount ValueRef[origin] DOM traversal.

from std.pathlib import Path
from std.testing import (
    assert_equal,
    assert_true,
    assert_false,
    assert_raises,
    TestSuite,
)

from json import loads, parse_document, Value, ValueRef, Document


def test_document_span_accessors_clean_and_escaped() raises:
    var raw = String('{"clean": "hello", "esc\\nkey": "line1\\nline2"}')
    var doc = parse_document(raw^)
    var root = doc.root_ref()
    assert_true(root.is_object())
    assert_equal(len(root), 2)
    assert_equal(String(root["clean"].string_span()), "hello")
    assert_equal(String(root["esc\nkey"].string_span()), "line1\nline2")
    assert_equal(root["clean"].string_value(), "hello")
    assert_equal(root["esc\nkey"].string_value(), "line1\nline2")


def test_value_string_span_view_and_owned() raises:
    # Tape-backed clean and escaped strings
    var v = loads('{"a": "plain", "b": "with\\tescape"}')
    var va = v["a"]
    var vb = v["b"]
    assert_equal(String(va.string_span()), "plain")
    assert_equal(String(vb.string_span()), "with\tescape")

    # Owned (constructed) Value
    var owned = Value(String("owned string"))
    assert_equal(String(owned.string_span()), "owned string")


def test_value_as_ref_and_error_on_owned() raises:
    var v = loads('{"nums": [10, -20, 3.5, true, false, null]}')
    var r = v.as_ref()
    assert_true(r.is_object())
    var nums = r["nums"]
    assert_true(nums.is_array())
    assert_equal(len(nums), 6)
    assert_equal(Int(nums[0].int_value()), 10)
    assert_equal(Int(nums[1].int_value()), -20)
    assert_equal(nums[2].float_value(), 3.5)
    assert_true(nums[3].is_bool())
    assert_true(nums[3].bool_value())
    assert_false(nums[4].bool_value())
    assert_true(nums[5].is_null())
    # Negative index
    assert_true(nums[-1].is_null())
    assert_equal(Int(nums[-6].int_value()), 10)

    # Owned Value raises on as_ref()
    var owned = Value.object()
    with assert_raises():
        _ = owned.as_ref()


def test_valueref_uint_and_wide_int() raises:
    var raw = String(
        '{"big_i": 1000000000000000000, "big_u": 18446744073709551615}'
    )
    var doc = parse_document(raw^)
    var r = doc.root_ref()
    assert_true(r["big_i"].is_int())
    assert_equal(r["big_i"].int_value(), Int64(1000000000000000000))
    assert_true(r["big_u"].is_uint())
    assert_equal(r["big_u"].uint_value(), UInt64(18446744073709551615))


def test_valueref_iteration_and_lookup() raises:
    var raw = String(
        '{"users": [{"name": "Ada", "score": 99}, {"name": "Grace", "score":'
        " 100}]}"
    )
    var doc = parse_document(raw.as_bytes())
    var root = doc.root_ref()
    assert_true("users" in root)
    assert_false("missing" in root)
    assert_false(Bool(root.get("missing")))
    assert_true(Bool(root.get("users")))

    var total_score: Int64 = 0
    var names = String()
    for user in root["users"]:
        for kv in user.items():
            if kv[0] == "name":
                names += String(kv[1].string_span())
                names += ","
            elif kv[0] == "score":
                total_score += kv[1].int_value()

    assert_equal(names, "Ada,Grace,")
    assert_equal(total_score, Int64(199))


def _walk_v(x: Value) raises -> Int:
    if x.is_object():
        var s = 0
        for pair in x.items():
            s += pair[0].byte_length() + _walk_v(pair[1])
        return s
    if x.is_array():
        var s = 0
        for ch in x:
            s += _walk_v(ch)
        return s
    if x.is_string():
        return x.string_value().byte_length()
    if x.is_int():
        return Int(x.int_value())
    if x.is_float():
        return Int(x.float_value())
    if x.is_bool():
        return 1 if x.bool_value() else 0
    return 0


def _walk_r(x: ValueRef[_]) -> Int:
    if x.is_object():
        var s = 0
        for pair in x.items():
            s += len(pair[0].as_bytes()) + _walk_r(pair[1])
        return s
    if x.is_array():
        var s = 0
        for ch in x:
            s += _walk_r(ch)
        return s
    if x.is_string():
        return len(x.string_span().as_bytes())
    if x.is_int():
        return Int(x.int_value())
    if x.is_float():
        return Int(x.float_value())
    if x.is_bool():
        return 1 if x.bool_value() else 0
    return 0


def test_valueref_matches_value_walk_on_twitter() raises:
    var raw: String
    try:
        raw = Path("benchmark/datasets/twitter.json").read_text()
    except:
        return

    var v = loads(raw.copy())
    var doc = parse_document(raw^)

    assert_equal(_walk_v(v), _walk_r(doc.root_ref()))
    assert_equal(_walk_v(v), _walk_r(v.as_ref()))


def main() raises:
    print("=" * 60)
    print("test_valueref.mojo")
    print("=" * 60)
    print()
    TestSuite.discover_tests[__functions_in_module()]().run()
