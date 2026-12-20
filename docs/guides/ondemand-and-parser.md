---
title: On-Demand & Reusable Parser
section: Guides
order: 1
summary: Achieve multi-GB/s CPU parsing using the reusable Parser workspace, ValueRef, and Stage-1 indexed On-Demand scanning.
---

# On-Demand & Reusable Parser

When parsing JSON in tight loops or extracting a small subset of fields from large payloads, avoiding per-node `ArcPointer` refcounting and per-call heap allocations yields a **2–6x speedup** over `loads(...)` + `Value` traversal.

## Reusable `Parser` workspace

`Parser` owns pre-allocated Stage-1 (`StructuralIndex`) and Stage-2 (`Document` tape, pools, `unescaped_buf`, `headers_scratch`, and container stack) buffers and reuses them across calls — analogous to `simdjson::dom::parser` and `simdjson::ondemand::parser`.

### DOM parsing with `Parser.parse()`

```mojo
from json.prelude import *

def sum_scores(payloads: List[String]) raises -> Int64:
    var parser = Parser()
    var total: Int64 = 0
    for i in range(len(payloads)):
        var root = parser.parse(payloads[i].as_bytes())
        for user in root["users"]:
            total += user["score"].int_value()
    return total
```

- `parser.parse(s^)` moves an owned `String` straight into the internal `Document` with **zero input copy** and zero buffer reallocation.
- `parser.parse(bytes)` copies into the reused input buffer in place, validates UTF-8 during Stage 1, and returns a zero-refcount `ValueRef[origin_of(parser._doc)]`.
- If a document fails to parse (syntax error, invalid UTF-8, `max_depth` exceeded), `Parser` clears its transient buffers automatically and stays clean for the next call.

### On-Demand scanning with `Parser.iterate()`

```mojo
from json.prelude import *

def extract_last_id(mut parser: Parser, raw: String) raises -> Int64:
    var doc = parser.iterate(raw)
    return doc["search_metadata"]["max_id"].as_int64()
```

`parser.iterate(raw)` runs 64-byte SIMD Stage 1 into `parser`'s reused `StructuralIndex` (zero allocations after warmup) and returns an `OnDemandRef` borrowing `raw` and `parser`'s index.

## Stage-1 indexed On-Demand (`on_demand`)

For one-shot selective reads without keeping a `Parser`, call `on_demand(raw)`:

```mojo
from json.prelude import *

var doc = on_demand(raw)

# Chained field and array lookups
var name = doc["users"][0]["name"].string_span()   # zero-copy StringSpan!
var age = doc["users"][0]["age"].as_int()

# RFC 6901 JSON Pointer navigation
var lat = doc.at("/services/1/latency_ms").as_float()
var missing = doc.try_at("/services/99/host")       # Optional -> None

# Decode a nested subtree directly into a Mojo struct
var item = doc.at("/services/1").decode[Service]()
```

### Validation semantics (matching `simdjson::ondemand`)

Stage 1 validates the entire input in one SIMD pass at ~5.6–6.3 GB/s:

- **Always caught immediately** (even inside skipped containers): invalid UTF-8 anywhere in the document, unescaped control bytes (`< 0x20`) inside any string, unterminated strings, and unbalanced `{}` / `[]` delimiters.
- **Strictly validated on access**: every visited object/array (including leading/trailing commas), every accessed scalar (`as_int`, `as_float`, `as_bool`, `expect_null`), every accessed string (`string_span`, `as_string`), and every `.decode[T]()` target is checked against RFC 8259.
- **Full document validation**: call `doc.validate()` whenever you need strict RFC 8259 validation of unvisited subtrees and trailing content without building a DOM tape.

## Zero-copy NDJSON streaming

`on_demand_ndjson` yields one `OnDemandDocument` slice per non-empty line without allocating line `String`s:

```mojo
from json.prelude import *

var total: Float64 = 0.0
for line in on_demand_ndjson(ndjson_payload):
    total += line["latency_ms"].as_float()
```

## Zero-copy strings: `string_span()` vs `string_value()`

Both `ValueRef`, `Value`, and `OnDemandValue` provide zero-copy string reads:

- **`ValueRef.string_span()` / `Value.string_span()`** — returns a `StringSpan` directly into `Document.input` (for clean strings) or `Document.unescaped_buf` (for escaped strings) with **zero allocation** in both cases.
- **`OnDemandValue.string_span()`** — returns a `StringSpan` directly into the caller's raw input buffer in O(1) for clean strings, and raises if the string contains backslash escapes (call `as_string()` when escapes may appear).
