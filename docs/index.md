---
title: Getting Started
section: Start here
order: 1
summary: High-performance JSON for Mojo. Install json, parse and serialize your first documents, and pick the right read path.
---

# Getting Started

`json` is a JSON library for Mojo. It has a pure-Mojo two-pass CPU parser, GPU parsing on NVIDIA, AMD, and Apple Metal, a tape-backed `Document` shared by every backend, reflection serde, and JSONPath, JSON Pointer, JSON Patch, and JSON Schema. The simdjson FFI shim is opt-in. New here? Start with the [tutorial](tutorial/01-loads-and-dumps.md).

```mojo
from json import loads, dumps

var data = loads('{"name": "Alice", "scores": [95, 87, 92]}')
print(data["name"].string_value())     # Alice
print(data["scores"][0].int_value())   # 95
print(dumps(data, indent="  "))        # pretty print
```

## Why json

- The default CPU parser is pure Mojo with no FFI on the hot path. It is a 64-byte SIMD two-pass parser that emits a packed `Document` tape with exact float parsing and fused UTF-8 validation, and reaches up to 2.8 GB/s DOM and 3.9 GB/s On-Demand. The simdjson FFI shim is opt-in via `target="cpu-simdjson"`.
- One representation has several CPU read modes. Use `loads` + `Value` for ergonomic DOM access and COW mutation (`doc.set_at("/a/b", v)`), `parse_document` + `ValueRef` for zero-refcount borrowed tape traversal, reusable `Parser` (`parse` / `iterate`) to reuse buffers across calls, or `on_demand` / `on_demand_ndjson` for zero-tape direct scanning with chained indexing, RFC 6901 JSON Pointer (`at` / `try_at`), and `.decode[T]()`.
- On big files the GPU reaches up to 13 GB/s on AMD MI355X, 7.8 GB/s on NVIDIA B200, and 3.1 GB/s on Apple M3 Pro; see [Performance](performance.md).
- Reflection serde needs no mapping code. `serialize_json(struct)` and `deserialize_json[T](json)` walk struct fields at compile time, with zero-copy `BorrowedStr` support via `deserialize_json_borrowed` and single-type overrides via `JsonSerializable` / `JsonDeserializable`.
- Parsing follows RFC 8259 by default; opt into comments, trailing commas, and a custom max-depth via `ParserConfig`, or tighten to I-JSON (RFC 7493) with `ParserConfig.interoperable()`.
- Conformance is a build gate: RFC 8259, RFC 7493, RFC 6901, RFC 6902, RFC 7396, RFC 9535, RFC 9485, and JSON Schema 2020-12 all run in CI on Linux and macOS with zero unexpected failures.
- Five `mozz` fuzz harnesses (parser, simdjson FFI, Value access, JSONPath, NDJSON) run alongside an AddressSanitizer sweep over the FFI and tape boundaries.

## Install

Add `json` from [mojo-forge](https://prefix.dev/channels/mojo-forge) to your project's `pixi.toml`:

```toml
[workspace]
channels = [
  "https://prefix.dev/mojo-forge",
  "https://conda.modular.com/max",
  "https://prefix.dev/conda-forge",
]

[dependencies]
json = ">=0.5.0,<0.6"
```

```bash
pixi install
```

Requires [pixi](https://pixi.sh). `mojo` and `simdjson` install as transitive dependencies, and the `simdjson` FFI wrapper is prebuilt in the package for `linux-64`, `linux-aarch64` and `osx-arm64`. Nothing from Modular's MAX distribution is installed: the CPU path does not use it.

For the latest development version from git (requires `preview = ["pixi-build"]` under `[workspace]`):

```toml
[dependencies]
json = { git = "https://github.com/ehsanmok/json.git", branch = "main" }
```

### GPU parsing is opt-in

The GPU pipeline needs `max-core`, which is governed by the [MAX License](https://www.modular.com/legal/max-license) rather than MIT. It is never installed by depending on `json`; add it yourself when you need GPU acceleration on NVIDIA CUDA 7.0+, AMD ROCm 6+, or Apple Silicon:

```toml
[dependencies]
json     = ">=0.5.0,<0.6"
max-core = "==26.8"   # GPU only, MAX License
```

```mojo
from json.gpu import loads, load

var data = loads[target="gpu"](huge_json)
var file = load[target="gpu"]("huge.json")
```

Same `loads` and `target` parameter as `json.loads`: every non-GPU target forwards to the CPU parser, so switching backends is a change of import rather than a change of call. Read the [MAX License](https://www.modular.com/legal/max-license) before adding `max-core`.

## Quick start

For everyday code, import the curated prelude:

```mojo
from json.prelude import *

def main() raises:
    var data = loads('{"name": "Alice", "scores": [95, 87, 92]}')
    print(data["name"].string_value())     # Alice
    print(data["scores"][0].int_value())   # 95
    print(dumps(data, indent="  "))        # pretty print

    var config = load("config.json")
    var logs   = load[format="ndjson"]("events.ndjson")  # List[Value]
```

`json.prelude` re-exports `loads`, `dumps`, `load`, `dump`, `Parser`, `parse_document`, `on_demand`, `on_demand_ndjson`, `Value`, `Null`, `ParserConfig`, `SerializerConfig`, and the reflection serde shortcuts (`serialize_json`, `deserialize_json`, `deserialize_json_borrowed`, `BorrowedStr`, `try_deserialize_json`). Domain-specific modules are imported explicitly when needed (`json.jsonpath`, `json.patch`, `json.schema`, `json.streaming`, `json.lazy`, `json.gpu`).

## Choosing the right read path

| Need | API | Why |
|---|---|---|
| Exploration, mutation, `dumps` round-trips | `loads(s)` → `Value` | Python-like indexing, equality, COW mutation, RFC 6901 `at()` |
| Fast full-DOM read with zero refcount traffic | `parse_document(s)` → `ValueRef` | Borrows the packed `Document` tape directly; `string_span()` is zero-copy |
| High-throughput loops parsing many documents | `var p = Parser(); p.parse(s^)` | Reuses buffers across calls with zero steady-state heap allocations |
| Extract selected fields from large JSON | `on_demand(s)` or `p.iterate(s)` | Skips unwanted containers lazily with zero tape allocation |
| Typed structs with zero boilerplate | `deserialize_json[T](s)` | Streams directly from JSON bytes into struct fields |
| Multi-hundred-MB files on NVIDIA / AMD / Apple GPU | `json.gpu.loads[target="gpu"](s)` | Fused GPU structural scan + stream compaction |

## Configuration

```mojo
from json.prelude import *

# Strict RFC 7493 I-JSON (no duplicate object keys, no unpaired surrogates)
var strict = loads(raw, ParserConfig.interoperable())

# Lenient config files (comments, trailing commas, depth cap)
var lenient = loads(
    raw,
    ParserConfig(max_depth=64, allow_comments=True, allow_trailing_comma=True),
)

# Custom formatting
var pretty = dumps(
    strict,
    SerializerConfig(indent="  ", sort_keys=True, escape_unicode=True),
)
```

## Where to go next

- [Tutorial](tutorial/01-loads-and-dumps.md): seven chapters, from `loads` to streaming.
- [On-Demand & Reusable Parser](guides/ondemand-and-parser.md): reusable `Parser`, `ValueRef`, `on_demand`, and `on_demand_ndjson`.
- [Reflection & Zero-Copy Serde](guides/serde.md): zero-boilerplate struct serialization and zero-copy `BorrowedStr` decoding.
- [Architecture](architecture.md): tape layout, standards conformance catalogs, and CPU/GPU backend design.
- [Performance](performance.md): CPU benchmarks vs native C++ `simdjson`, GPU vs `cuJSON`, and optimization breakdown.
