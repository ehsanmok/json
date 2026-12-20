---
title: Reflection & Zero-Copy Serde
section: Guides
order: 2
summary: Serialize and deserialize Mojo structs directly to and from JSON bytes with zero boilerplate and optional zero-copy BorrowedStr fields.
---

# Reflection & Zero-Copy Serde

`json.reflection` uses Mojo's compile-time struct reflection to serialize and deserialize ordinary Mojo structs straight to and from raw JSON bytes — skipping intermediate `Value` trees and `Document` tapes completely.

## Basic struct serialization & deserialization

```mojo
from json.prelude import *

@fieldwise_init
struct Metric(Defaultable, Movable):
    var host: String
    var latency_ms: Float64
    var ok: Bool

    def __init__(out self):
        self.host = ""
        self.latency_ms = 0.0
        self.ok = False

def main() raises:
    var m = Metric("edge-1", 1.42, True)
    var encoded = serialize_json(m)
    # {"host":"edge-1","latency_ms":1.42,"ok":true}

    var decoded = deserialize_json[Metric](encoded)
    print(decoded.host, decoded.latency_ms, decoded.ok)
```

Supported field types out of the box include `Int`, `Int8..64`, `UInt8..64`, `Float32`, `Float64`, `Bool`, `String`, `BorrowedStr[origin]`, `Optional[T]`, `List[T]`, `Dict[String, T]`, `Value` (raw passthrough), `RawJson`, nested `List` / `Optional` combinations, and arbitrarily nested structs. For full control on a single type, implement `JsonSerializable` / `JsonDeserializable`; the rest of the struct keeps using reflection.

## Zero-copy deserialization with `BorrowedStr`

When most string fields do not contain backslash escapes, replace `String` with `BorrowedStr[origin]` and call `deserialize_json_borrowed`:

```mojo
from json.prelude import *

struct Event[origin: ImmOrigin](Defaultable, Movable):
    var service: BorrowedStr[Self.origin]
    var message: BorrowedStr[Self.origin]
    var code: Int

    def __init__(out self):
        self.service = BorrowedStr[Self.origin]()
        self.message = BorrowedStr[Self.origin]()
        self.code = 0

def parse_event(raw: String) raises:
    var bytes = raw.as_bytes()
    var ev = deserialize_json_borrowed[Event[origin_of(bytes)]](bytes)
    # Unescaped fields point directly into `bytes` with zero allocation;
    # escaped fields transparently unescape into an owned String.
    print(ev.service.as_span(), "borrowed?", ev.service.is_borrowed())
    print(ev.message.as_span(), "borrowed?", ev.message.is_borrowed())
```

## Non-raising fallback (`try_deserialize_json`)

When malformed input is expected (e.g. untrusted API payloads), `try_deserialize_json[T](raw)` returns `Optional[T]` instead of raising.

## Combining with On-Demand

Any `OnDemandValue` or `OnDemandDocument` can decode a single nested subtree directly into a reflected struct without deserializing the surrounding envelope:

```mojo
var doc = on_demand(large_response)
var first_metric = doc.at("/metrics/0").decode[Metric]()
```

## Low-level byte writer (`JsonWriter`)

For custom wire formats or zero-allocation serialization into a reusable buffer, use `serialize_json_into` or `json.writer.JsonWriter` directly.
