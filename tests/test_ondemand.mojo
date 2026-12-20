"""Tests for the zero-copy On-Demand JSON API (`json/ondemand.mojo`)."""

from std.collections import List
from std.pathlib import Path
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from json import (
    BorrowedStr,
    OnDemandDocument,
    loads,
    on_demand,
    on_demand_ndjson,
)


@fieldwise_init
struct Item(Copyable, Defaultable):
    var id: Int
    var name: String
    var price: Float64

    def __init__(out self):
        self.id = 0
        self.name = ""
        self.price = 0.0


@fieldwise_init
struct BorrowedItem[o: ImmOrigin](Copyable, Defaultable):
    var id: Int
    var name: BorrowedStr[Self.o]
    var price: Float64

    def __init__(out self):
        self.id = 0
        self.name = BorrowedStr[Self.o]()
        self.price = 0.0


def test_chained_indexing_and_scalars() raises:
    var payload = String(
        '{"users":[{"name":"Ada","age":36,"active":true,"score":99.5,'
        '"note":null,"big":18446744073709551615},{"name":"Grace","age":85}]}'
    )
    var doc = on_demand(payload)
    assert_equal(doc["users"][0]["name"].string_span(), "Ada")
    assert_equal(doc["users"][0]["age"].as_int(), 36)
    assert_equal(doc["users"][0]["age"].as_int64(), Int64(36))
    assert_true(doc["users"][0]["active"].as_bool())
    assert_equal(doc["users"][0]["score"].as_float(), 99.5)
    assert_true(doc["users"][0]["note"].is_null())
    doc["users"][0]["note"].expect_null()
    assert_equal(doc["users"][0]["big"].as_uint(), UInt64(18446744073709551615))
    assert_equal(doc["users"][1]["name"].string_span(), "Grace")
    assert_equal(doc["users"][1]["age"].as_int(), 85)
    print("  test_chained_indexing_and_scalars passed")


def test_find_field_forward_and_wraparound() raises:
    var payload = String(
        '{"a":1,"b":{"nested":[10,20,30]},"c":"hello","d":4.25}'
    )
    var doc = on_demand(payload)
    var obj = doc.as_object()

    # Forward scan
    assert_equal(obj.find_field("a").as_int(), 1)
    assert_equal(obj.find_field("c").string_span(), "hello")
    assert_equal(obj.find_field("d").as_float(), 4.25)

    # Wrap-around to earlier fields
    assert_equal(obj.find_field("b")["nested"][2].as_int(), 30)
    assert_equal(obj.find_field("a").as_int(), 1)

    with assert_raises():
        _ = obj.find_field("missing")

    print("  test_find_field_forward_and_wraparound passed")


def test_escaped_strings_and_keys() raises:
    var payload = String('{"\\u006b":"line1\\nline2","plain":"clean"}')
    var doc = on_demand(payload)
    assert_equal(doc.find_field("k").as_string(), "line1\nline2")
    assert_equal(doc.find_field("plain").string_span(), "clean")

    # string_span rejects escaped strings and directs callers to as_string()
    with assert_raises():
        _ = doc.find_field("k").string_span()

    print("  test_escaped_strings_and_keys passed")


def test_array_and_object_iteration() raises:
    var payload = String(
        '{"items":[{"id":1,"name":"widget","price":9.5},'
        '{"id":2,"name":"gadget","price":19.25}],'
        '"meta":{"x":10,"y":20}}'
    )
    var doc = on_demand(payload)

    # Direct `for item in doc["items"]:`
    var total_price: Float64 = 0.0
    var count = 0
    for item in doc["items"]:
        var decoded = item.decode[Item]()
        count += 1
        total_price += decoded.price
    assert_equal(count, 2)
    assert_equal(total_price, 28.75)

    # Raising array cursor via next_value()
    var arr = doc["items"].as_array()
    var ids = List[Int]()
    while True:
        var maybe = arr.next_value()
        if not maybe:
            break
        ids.append(maybe.value()["id"].as_int())
    assert_equal(len(ids), 2)
    assert_equal(ids[0], 1)
    assert_equal(ids[1], 2)

    # Object iteration
    var meta = doc["meta"].as_object()
    var sum_vals = 0
    var seen_keys = List[String]()
    for field in meta.items():
        seen_keys.append(field.key_string())
        sum_vals += field.value().as_int()
    assert_equal(len(seen_keys), 2)
    assert_equal(seen_keys[0], "x")
    assert_equal(seen_keys[1], "y")
    assert_equal(sum_vals, 30)

    print("  test_array_and_object_iteration passed")


def test_decode_bridge_and_borrowed_struct() raises:
    var payload = String('{"id":7,"name":"zero_copy","price":3.5}')
    var bytes = payload.as_bytes()
    var doc = on_demand(bytes)

    var item = doc.decode[Item]()
    assert_equal(item.id, 7)
    assert_equal(item.name, "zero_copy")
    assert_equal(item.price, 3.5)

    var bitem = doc.decode[BorrowedItem[origin_of(bytes)]]()
    assert_equal(bitem.id, 7)
    assert_true(bitem.name.is_borrowed())
    assert_equal(bitem.name.to_string(), "zero_copy")
    assert_equal(bitem.price, 3.5)

    print("  test_decode_bridge_and_borrowed_struct passed")


def test_raw_json_and_validation() raises:
    var payload = String('{"skip":{"nested":[1,2,{"a":"b"}]},"keep":42}')
    var doc = on_demand(payload)
    doc.validate()
    assert_equal(
        String(unsafe_from_utf8=doc["skip"].raw_json()),
        '{"nested":[1,2,{"a":"b"}]}',
    )
    assert_equal(doc["keep"].as_int(), 42)

    # Stage 1 catches unescaped control chars, invalid UTF-8, unterminated
    # strings, and unbalanced brackets even inside skipped containers.
    var bad_ctrl = String('{"skip":"unterminated\ncontrol","keep":42}')
    with assert_raises():
        _ = on_demand(bad_ctrl)["keep"]

    var bad_unclosed = String('{"skip":"unterminated,"keep":42}')
    with assert_raises():
        _ = on_demand(bad_unclosed)["keep"]

    var bad_brackets = String('{"skip":[1,2},"keep":42}')
    with assert_raises():
        _ = on_demand(bad_brackets)["keep"]

    var bad_utf8 = List[UInt8]()
    for b in String('{"skip":"').as_bytes():
        bad_utf8.append(b)
    bad_utf8.append(UInt8(0xFF))
    for b in String('","keep":42}').as_bytes():
        bad_utf8.append(b)
    with assert_raises():
        _ = on_demand(Span(bad_utf8))["keep"]

    # Matching simdjson::ondemand semantics: lazy scalar / trailing-comma
    # errors inside unvisited containers do not block accessing other fields,
    # and are strictly caught when visited or via doc.validate().
    var bad1 = String('{"skip":[1,2,],"keep":42}')
    var doc1 = on_demand(bad1)
    assert_equal(doc1["keep"].as_int(), 42)
    with assert_raises():
        var arr = doc1["skip"].as_array()
        while Bool(arr.next_value()):
            pass
    with assert_raises():
        doc1.validate()

    var bad2 = String('{"skip":{"a":tru},"keep":42}')
    var doc2 = on_demand(bad2)
    assert_equal(doc2["keep"].as_int(), 42)
    with assert_raises():
        _ = doc2["skip"]["a"].as_bool()
    with assert_raises():
        doc2.validate()

    var trailing = String('{"a":1} extra')
    with assert_raises():
        on_demand(trailing).validate()

    print("  test_raw_json_and_validation passed")


def test_simd_skip_on_twitter_dataset() raises:
    var path = Path("benchmark/datasets/twitter.json")
    if not path.exists():
        print("  test_simd_skip_on_twitter_dataset skipped (no dataset)")
        return
    var raw = path.read_text()
    var doc = on_demand(raw)

    # `search_metadata` sits at the very end of twitter.json after ~630 KB of
    # `statuses`, exercising the 64-byte CLMUL SIMD container skipper at scale.
    var count = doc["search_metadata"]["count"].as_int()
    var max_id_str = doc["search_metadata"]["max_id_str"].string_span()

    # Cross-check against DOM `loads`
    var dom = loads(raw)
    assert_equal(Int64(count), dom["search_metadata"]["count"].int_value())
    assert_equal(
        String(max_id_str), dom["search_metadata"]["max_id_str"].string_value()
    )

    # Iterate all 100 statuses On-Demand and sum ids
    var od_sum: Int64 = 0
    var od_n = 0
    for st in doc["statuses"]:
        od_sum += st["id"].as_int64()
        od_n += 1

    var dom_sum: Int64 = 0
    var statuses = dom["statuses"]
    for i in range(statuses.array_count()):
        dom_sum += statuses[i]["id"].int_value()

    assert_equal(od_n, statuses.array_count())
    assert_equal(od_sum, dom_sum)
    print("  test_simd_skip_on_twitter_dataset passed")


def test_json_pointer_at_and_try_at() raises:
    var payload = String(
        '{"users":[{"name":"Ada","score":99},{"name":"Grace","score":100}],'
        '"a/b":{"c~d":42},"":7,"scalar":true}'
    )
    var doc = on_demand(payload)

    # Empty pointer returns root
    assert_true(doc.at("")["scalar"].as_bool())
    assert_true(doc.try_at("").value()["scalar"].as_bool())

    # Nested object + array traversal
    assert_equal(String(doc.at("/users/0/name").string_span()), "Ada")
    assert_equal(doc.at("/users/1/score").as_int(), 100)
    # Relative pointer from sub-value
    assert_equal(String(doc["users"].at("/1/name").string_span()), "Grace")

    # RFC 6901 escapes (~1 -> '/', ~0 -> '~') and empty-string key "/"
    assert_equal(doc.at("/a~1b/c~0d").as_int(), 42)
    assert_equal(doc.at("/").as_int(), 7)

    # try_at returns None for missing keys, out-of-range/invalid indices, scalar descent
    assert_false(Bool(doc.try_at("/users/99")))
    assert_false(Bool(doc.try_at("/users/-1")))
    assert_false(Bool(doc.try_at("/users/01")))
    assert_false(Bool(doc.try_at("/users/notanumber")))
    assert_false(Bool(doc.try_at("/missing/key")))
    assert_false(Bool(doc.try_at("/scalar/child")))
    assert_equal(doc.try_at("/users/0/score").value().as_int(), 99)

    # at() raises on missing paths / out-of-range / scalar descent
    with assert_raises():
        _ = doc.at("/users/2")
    with assert_raises():
        _ = doc.at("/users/-1")
    with assert_raises():
        _ = doc.at("/missing")
    with assert_raises():
        _ = doc.at("/scalar/child")

    # Both at() and try_at() raise on malformed JSON Pointers
    with assert_raises():
        _ = doc.at("users/0")
    with assert_raises():
        _ = doc.try_at("users/0")
    with assert_raises():
        _ = doc.try_at("/a~2b")
    print("  test_json_pointer_at_and_try_at passed")


def test_on_demand_ndjson() raises:
    var payload = String(
        '{"id":1,"name":"alpha","price":1.5}\n'
        "\n"
        "   \t  \r\n"
        '{"id":2,"name":"beta","price":2.5}\r\n'
        '{"id":3,"name":"gamma","price":3.5}'
    )
    var ids = List[Int]()
    var names = List[String]()
    var total: Float64 = 0.0
    for rec in on_demand_ndjson(payload):
        ids.append(rec["id"].as_int())
        names.append(String(rec["name"].string_span()))
        var item = rec.decode[Item]()
        assert_equal(item.id, rec["id"].as_int())
        total += item.price

    assert_equal(len(ids), 3)
    assert_equal(ids[0], 1)
    assert_equal(ids[1], 2)
    assert_equal(ids[2], 3)
    assert_equal(names[0], "alpha")
    assert_equal(names[1], "beta")
    assert_equal(names[2], "gamma")
    assert_equal(total, 7.5)

    # Empty / whitespace-only NDJSON yields zero records
    var empty = String("  \n\r\n\t ")
    var count = 0
    for _ in on_demand_ndjson(empty):
        count += 1
    assert_equal(count, 0)
    print("  test_on_demand_ndjson passed")


def main() raises:
    print("Running On-Demand API tests...")
    test_chained_indexing_and_scalars()
    test_find_field_forward_and_wraparound()
    test_escaped_strings_and_keys()
    test_array_and_object_iteration()
    test_decode_bridge_and_borrowed_struct()
    test_raw_json_and_validation()
    test_simd_skip_on_twitter_dataset()
    test_json_pointer_at_and_try_at()
    test_on_demand_ndjson()
    print("All On-Demand API tests passed!")
