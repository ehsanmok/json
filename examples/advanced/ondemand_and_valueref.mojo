# High-throughput On-Demand, ValueRef, and zero-copy borrowed serde
#
# Demonstrates the three v0.5.0 zero-overhead CPU read paths:
#   1. On-Demand (`on_demand` / `on_demand_ndjson`): scan raw UTF-8 bytes
#      directly with zero DOM/tape allocation; supports chained indexing,
#      RFC 6901 JSON Pointer (`at` / `try_at`), and `.decode[T]()`.
#   2. `parse_document` + `ValueRef`: borrow a parsed tape directly with
#      zero refcount traffic, plus `Value.string_span()` zero-copy reads.
#   3. `BorrowedStr` + `deserialize_json_borrowed`: deserialize structs
#      whose unescaped string fields point straight into the input bytes.

from json.prelude import *


@fieldwise_init
struct Metric(Defaultable, Movable):
    var host: String
    var latency_ms: Float64

    def __init__(out self):
        self.host = ""
        self.latency_ms = 0.0


struct BorrowedEvent[origin: ImmOrigin](Defaultable, Movable):
    var service: BorrowedStr[Self.origin]
    var message: BorrowedStr[Self.origin]
    var code: Int

    def __init__(out self):
        self.service = BorrowedStr[Self.origin]()
        self.message = BorrowedStr[Self.origin]()
        self.code = 0


def main() raises:
    print("On-Demand, ValueRef & Zero-Copy Examples")
    print("=" * 50)
    print()

    var payload = String(
        '{"meta":{"env":"prod","region":"us-west-2"},'
        '"services":['
        '{"host":"api-1","latency_ms":1.42},'
        '{"host":"api-2","latency_ms":2.15}'
        "]}"
    )

    # ==========================================================
    # 1. On-Demand parsing: chained indexing, JSON Pointer, .decode[T]()
    # ==========================================================
    print("1. On-Demand (zero-tape scan):")
    var doc = on_demand(payload)

    # Chained key/index navigation + zero-copy string_span()
    var env = doc["meta"]["env"].string_span()
    var first_host = doc["services"][0]["host"].string_span()
    print("   env =", env, "| first_host =", first_host)

    # RFC 6901 JSON Pointer navigation
    var second_latency = doc.at("/services/1/latency_ms").as_float()
    var missing = doc.try_at("/services/99/host")
    print(
        "   /services/1/latency_ms =",
        second_latency,
        "| missing present?",
        Bool(missing),
    )

    # Decode a single nested subtree directly into a Mojo struct
    var second = doc.at("/services/1").decode[Metric]()
    print("   decoded Metric:", second.host, second.latency_ms)
    print()

    # ==========================================================
    # 2. Zero-copy On-Demand NDJSON streaming
    # ==========================================================
    print("2. On-Demand NDJSON (zero line-String allocation):")
    var ndjson = String(
        '{"host":"edge-1","latency_ms":0.8}\n'
        '{"host":"edge-2","latency_ms":1.1}\r\n'
        "\n"
        '{"host":"edge-3","latency_ms":0.95}\n'
    )
    var total_latency: Float64 = 0.0
    var count = 0
    for line_doc in on_demand_ndjson(ndjson):
        var m = line_doc.decode[Metric]()
        total_latency += m.latency_ms
        count += 1
        print("   line", count, "->", m.host, m.latency_ms)
    print("   total latency:", total_latency)
    print()

    # ==========================================================
    # 3. parse_document + ValueRef & Value.string_span()
    # ==========================================================
    print("3. parse_document + ValueRef (zero refcount traffic):")
    var parsed_doc = parse_document(payload)
    var root = parsed_doc.root_ref()
    print("   region via ValueRef:", root["meta"]["region"].string_span())
    for item in root["services"]:
        print(
            "   service:",
            item["host"].string_span(),
            item["latency_ms"].float_value(),
        )

    # Standard Value also exposes zero-copy string_span()
    var dom = loads(payload)
    print("   env via Value.string_span():", dom["meta"]["env"].string_span())
    print()

    # ==========================================================
    # 4. BorrowedStr + deserialize_json_borrowed
    # ==========================================================
    print("4. BorrowedStr + deserialize_json_borrowed:")
    var event_json = String(
        '{"service":"auth","message":"token\\nok","code":200}'
    )
    var event_bytes = event_json.as_bytes()
    var ev = deserialize_json_borrowed[BorrowedEvent[origin_of(event_bytes)]](
        event_bytes
    )
    print(
        "   service:",
        ev.service.as_span(),
        "(borrowed?",
        ev.service.is_borrowed(),
        ")",
    )
    print(
        "   message:",
        ev.message.as_span(),
        "(borrowed?",
        ev.message.is_borrowed(),
        ")",
    )
    print("   code:", ev.code)
    print()

    print("Done!")
