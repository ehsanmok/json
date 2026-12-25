<h1 align="center">
  <img src="docs/logo.svg" alt="json" width="160">
  <br>json
</h1>

<p align="center">
  <a href="https://prefix.dev/channels/mojo-forge/packages/json"><img src="https://img.shields.io/badge/mojo--forge-v0.5.0-f97316?style=flat-square" alt="mojo-forge v0.5.0"></a>
  <a href="https://github.com/ehsanmok/json/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ehsanmok/json/ci.yml?branch=main&label=CI&style=flat-square" alt="CI"></a>
  <a href="https://ehsanmok.github.io/json/"><img src="https://img.shields.io/github/actions/workflow/status/ehsanmok/json/docs.yaml?branch=main&label=docs&style=flat-square" alt="Docs"></a>
  <a href="json/gpu/LICENSE-GPU.md"><img src="https://img.shields.io/badge/GPU-MAX%20License-orange?style=flat-square" alt="GPU: MAX License"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-eab308?style=flat-square" alt="License: MIT"></a>
</p>

<p align="center"><em>JSON for Mojo: a pure-Mojo CPU parser, optional GPU parsing, struct serde, and the query and validation standards.</em></p>

<p align="center">
  <a href="https://ehsanmok.github.io/json/"><strong>Documentation</strong></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://ehsanmok.github.io/json/docs/tutorial/01-loads-and-dumps/index.html">Tutorial</a> ·
  <a href="https://ehsanmok.github.io/json/docs/guides/ondemand-and-parser/index.html">Guides</a> ·
  <a href="https://ehsanmok.github.io/json/docs/performance/index.html">Performance</a> ·
  <a href="https://ehsanmok.github.io/json/json/index.html">API Reference</a>
</p>

```mojo
from json import dumps, loads


def main() raises:
    var data = loads('{"name": "Alice", "scores": [95, 87, 92]}')
    print(data["name"].string_value())
    print(data["scores"][0].int_value())
    print(dumps(data, indent="  "))
```

<!-- output -->
```text
Alice
95
{
  "name": "Alice",
  "scores": [
    95,
    87,
    92
  ]
}
```

## What json is

`json` parses, writes, queries and validates JSON in Mojo. The default CPU parser is written in Mojo; the simdjson FFI shim is opt-in, and so is GPU parsing on NVIDIA, AMD and Apple Metal. Every backend produces the same tape-backed `Document`, so `Value` access, mutation, JSONPath, JSON Patch and Schema validation behave the same however the bytes arrived.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/overview.dark.excalidraw.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/overview.excalidraw.svg">
    <img src="docs/diagrams/overview.excalidraw.svg" alt="loads sends text to the Mojo, simdjson or GPU parser; all three produce a Document tape that Value reads and dumps writes" width="70%">
  </picture>
</p>

## Why json

- The default CPU parser is a 64-byte SIMD two-pass parser with no FFI on the hot path. It emits a packed `Document` tape with exact float parsing and fused UTF-8 validation, and reaches up to 2.8 GB/s DOM and 3.9 GB/s On-Demand. The simdjson FFI shim is opt-in via `target="cpu-simdjson"`.
- One representation has several CPU read modes. Use `loads` + `Value` for DOM access and copy-on-write mutation (`doc.set_at("/a/b", v)`), `parse_document` + `ValueRef` for zero-refcount borrowed tape traversal, a reusable `Parser` (`parse` / `iterate`) to reuse buffers across calls, or `on_demand` / `on_demand_ndjson` for zero-tape direct scanning with chained indexing, RFC 6901 JSON Pointer (`at` / `try_at`) and `.decode[T]()`.
- GPU parsing pays off on big files. [Numbers below](#performance), details in [`docs/performance.md`](./docs/performance.md).
- Reflection serde needs no mapping code. `serialize_json(struct)` and `deserialize_json[T](json)` walk struct fields at compile time. Use `BorrowedStr` + `deserialize_json_borrowed` for zero-copy string fields pointing into the input buffer, or override a single type with `JsonSerializable` / `JsonDeserializable`.
- Parsing follows RFC 8259 by default. `ParserConfig` opts into comments, trailing commas and a custom max depth, and `ParserConfig.interoperable()` tightens to I-JSON (RFC 7493).
- Conformance is a build gate: [every standard below](#standards-conformance) is checked by a catalog or a suite that runs in `pixi run tests-cpu`, which is what CI runs on Linux and macOS.
- Five mozz harnesses fuzz the parser, simdjson FFI, Value access, JSONPath and NDJSON, with a differential property that simdjson and the native parser must agree on canonical `dumps` output. An ASan harness covers the FFI and tape boundaries.

## What is in it

| | |
|---|---|
| [Parse and print](docs/tutorial/01-loads-and-dumps.md) | `loads`, `dumps`, `load`, `dump` |
| [Values](docs/tutorial/02-values.md) | Typed readers, lookups, iteration, copy-on-write edits |
| [Parsing modes](docs/tutorial/03-parsing-modes.md) | `ParserConfig`, `parse_document`, `on_demand`, reusable `Parser` |
| [Reflection serde](docs/tutorial/04-reflection.md) | Structs to JSON and back, with per-type overrides |
| [Pointer, path, patch](docs/tutorial/05-pointer-path-patch.md) | JSON Pointer, JSONPath, JSON Patch, Merge Patch |
| [Schema](docs/tutorial/06-schema.md) | JSON Schema draft 2020-12 |
| [NDJSON and streaming](docs/tutorial/07-ndjson-and-streaming.md) | Line-delimited data and large files |

## Standards conformance

Every row runs in `pixi run tests-cpu`, which is the CI test job on both Linux and macOS. A catalog runner asserts that the set of failing cases equals a declared list of known gaps, so a regression fails the build and so does fixing a gap without deleting its entry. Those lists are empty.

| Standard | Checks | Result | Where |
|---|---:|---|---|
| [RFC 8259](https://datatracker.ietf.org/doc/html/rfc8259) JSON | 312 asserted, 35 informational | 0 unexpected failures | `tests/conformance/rfc8259.json` |
| [RFC 7493](https://datatracker.ietf.org/doc/html/rfc7493) I-JSON | 6 asserted | 0 unexpected failures | `tests/conformance/rfc7493-ijson.json` |
| [RFC 6901](https://datatracker.ietf.org/doc/html/rfc6901) JSON Pointer | 18 asserted | 0 unexpected failures | `tests/conformance/rfc6901-pointer.json` |
| [RFC 6902](https://datatracker.ietf.org/doc/html/rfc6902) JSON Patch | 27 asserted | 0 unexpected failures | `tests/conformance/rfc6902-patch.json` |
| [RFC 7396](https://datatracker.ietf.org/doc/html/rfc7396) Merge Patch | 21 asserted, 3 informational | 0 unexpected failures | `tests/conformance/rfc7396-merge-patch.json` |
| [JSON Schema 2020-12](https://json-schema.org/draft/2020-12) | 197 asserted | 0 unexpected failures, 44 of 44 keywords covered | `tests/conformance/jsonschema-2020-12.json` |
| [RFC 9535](https://datatracker.ietf.org/doc/html/rfc9535) JSONPath | 80 tests | all pass | `tests/test_jsonpath.mojo` |
| [RFC 9485](https://datatracker.ietf.org/doc/html/rfc9485) I-Regexp | 32 tests | all pass | `tests/test_regex.mojo` |

The six catalogs are transcribed from the specification texts, each case carrying the section it came from. RFC 8259's corpus also merges [JSONTestSuite](https://github.com/nst/JSONTestSuite); see [`tests/conformance/README.md`](./tests/conformance/README.md) for provenance. The two RFCs checked by unit tests rather than a catalog use the specifications' own worked examples: the JSONPath tests are organised by section, including the section 1.5 bookstore queries and about seventy queries that must be rejected.

Deviations are recorded: the informational rows are cases the RFC states at SHOULD level and this library decides differently; each carries its reason in the catalog.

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

Requires [pixi](https://pixi.sh). `mojo` and `simdjson` install as transitive dependencies, and the `simdjson` FFI wrapper is prebuilt in the package for `linux-64` and `osx-arm64`. Nothing from Modular's MAX distribution is installed: the CPU path does not use it.

For the latest development version from git (requires `preview = ["pixi-build"]` under `[workspace]`):

```toml
[dependencies]
json = { git = "https://github.com/ehsanmok/json.git", branch = "main" }
```

### GPU parsing is opt-in

The GPU pipeline needs `max-core`, which is governed by the [MAX License](https://www.modular.com/legal/max-license) rather than by this project's MIT licence. It is therefore not a dependency of `json`; you add it yourself:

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

Same `loads`, same `target` parameter as `json.loads`, and every non-GPU target is forwarded to the CPU parser, so switching backends is a change of import rather than a change of call. The import has to move because `json/parser.mojo` is the one module that must never reference the GPU code: Mojo resolves an import statement wherever it appears, even inside a `comptime if` branch that is false, so a single mention there would make `max-core` a requirement of `import json` for everyone.

Read the [MAX License](https://www.modular.com/legal/max-license) before you add that dependency: it places conditions on commercial and production use that MIT does not, and those are between you and Modular. See [`json/gpu/LICENSE-GPU.md`](./json/gpu/LICENSE-GPU.md).

Hardware: NVIDIA CUDA 7.0+, AMD ROCm 6+, or Apple Silicon. See [GPU compatibility](https://docs.modular.com/max/packages#gpu-compatibility).

## Quick start

<!-- compile-only -->
```mojo
from json.prelude import *  # loads, dumps, load, dump, Value, Null, ParserConfig, SerializerConfig, ...

def main() raises:
    var data = loads('{"name": "Alice", "scores": [95, 87, 92]}')
    print(data["name"].string_value())     # Alice
    print(data["scores"][0].int_value())   # 95
    print(dumps(data, indent="  "))        # pretty print

    var config = load("config.json")
    var logs   = load[format="ndjson"]("events.ndjson")  # List[Value]
```

`json.prelude` re-exports the everyday surface (`loads`, `dumps`, `load`, `dump`, `Parser`, `parse_document`, `on_demand`, `on_demand_ndjson`, `Value`, `Null`, `ParserConfig`, `SerializerConfig`, and the reflection serde shortcuts including `BorrowedStr` and `deserialize_json_borrowed`). Domain-specific surfaces (jsonpath, patch, schema, lazy, streaming, manual serde traits, simdjson FFI) stay in their own modules. Full list: [`json/prelude.mojo`](./json/prelude.mojo).

Reflection serde, GPU parsing, NDJSON, JSONPath, JSON Patch and JSON Schema each get a dedicated worked example under [`examples/`](./examples/), one per topic, indexed in [`examples/README.md`](./examples/README.md). Every example runs as part of `pixi run tests`.

Supported reflection field types include `Int`, `Int64`, `Bool`, `Float64`, `Float32`, `String`, `List[T]`, `Optional[T]`, nested structs, `Value` (raw passthrough), `Dict[String, T]`, and nested `List` / `Optional` combinations. For full control on a single type, implement `JsonSerializable` / `JsonDeserializable`; the rest of the struct keeps using reflection. See the [API reference](https://ehsanmok.github.io/json/).

## Documentation

The site is built with [mojodoc](https://github.com/ehsanmok/mojodoc) and published at [ehsanmok.github.io/json](https://ehsanmok.github.io/json/), with a searchable API reference and `llms.txt`.

| Page | What is in it |
|---|---|
| [Getting started](docs/index.md) | Installation, configuration, choosing a read path |
| [Tutorial](docs/tutorial/01-loads-and-dumps.md) | Seven chapters, from `loads` to streaming |
| [On-Demand & Reusable Parser](docs/guides/ondemand-and-parser.md) | `Parser`, `ValueRef`, Stage-1 indexed `on_demand`, NDJSON streaming |
| [Reflection & Zero-Copy Serde](docs/guides/serde.md) | Compile-time serde and `BorrowedStr` decoding |
| [Architecture](docs/architecture.md) | CPU and GPU backend design, tape layout, `Value` semantics |
| [Performance](docs/performance.md) | Benchmark methodology, before/after against `simdjson`, optimisations |
| [Benchmarks](benchmark/README.md) | Reproducible benchmark setup |
| [Examples](examples/README.md) | Basic, intermediate and advanced examples, all run by `pixi run tests` |

## Performance

### GPU on `twitter_large_record.json` (804 MB)

| Platform | Throughput | Pipeline |
|---|---:|---|
| AMD MI355X | 13 GB/s | lean (single-shot) |
| NVIDIA B200 | 7.8 GB/s | lean (single-shot, pinned wall-clock) |
| Apple M3 Pro | 3.1 GB/s | lean Metal (chunked at 64 MB) |

NVIDIA / AMD / Apple all run the same lean pipeline: a single fused kernel + positions-only stream compaction. The CPU tape adapter consumes only `gpu_result.structural` and walks the byte stream once to apply the in-string escape state machine, so no `pair_pos` array or popcount + hierarchical prefix-sum cascade is needed. GPU is only beneficial for files >100 MB on discrete cards.

### CPU on x86 (Mojo native vs native C++ `simdjson`)

Sapphire Rapids x86 (`-D ASSERT=none`, 3 warmup + 100 measured iterations, min-time-derived throughput):

| File | Size | `parser_parse` (`Parser`) | `parser_trav` (`ValueRef`) | `parser_ondem` (`on_demand`) | `simdjson` (`icelake` parse / trav / ondemand) |
|---|---:|---:|---:|---:|---:|
| `twitter.json` | 616 KB | 0.237 ms / **2.66 GB/s** | 0.279 ms / **2.27 GB/s** | 0.191 ms / **3.30 GB/s** | 5.19 / 3.59 / 6.52 GB/s |
| `citm_catalog.json` | 1.7 MB | 0.611 ms / **2.83 GB/s** | 0.742 ms / **2.33 GB/s** | 0.448 ms / **3.86 GB/s** | 5.17 / 3.39 / 6.83 GB/s |

Reproduce with `pixi run -e dev bench-cpu <file>` (runs native C++ `simdjson` first, then the Mojo parser under the same protocol). Stage 1 fuses hardware CLMUL (`pclmulqdq` / `pmull`) prefix-XOR escape tracking, SIMD UTF-8 validation, and AVX-512 `vpcompressd` bit-flattening (~5.6–6.3 GB/s); Stage 2 emits a zero-rescan tape with a flat `unescaped_buf` arena, SWAR 8-digit integers, and an exact 0-ULP Eisel-Lemire float parser. Reach for `Parser` (`parse` -> `ValueRef`, `iterate` -> `OnDemandRef`), `parse_document` + `ValueRef`, or `on_demand` / `on_demand_ndjson` on hot paths; see [`docs/guides/ondemand-and-parser.md`](./docs/guides/ondemand-and-parser.md) and [`docs/performance.md`](./docs/performance.md) for the full breakdown.

### Typed serde (read and write path)

`serialize_json` and `deserialize_json` go straight between a struct
and JSON bytes, with no intermediate `Value` or tape. Five record shapes,
100 records each, median of seven calibrated batches on x86
(`pixi run -e dev bench-serde`):

| Shape | Bytes | `deserialize_json` | `loads` + `Value` walk | `serialize_json` |
|---|---:|---:|---:|---:|
| message | 16 KB | 15.1 us | 45.2 us | 5.4 us |
| document | 47 KB | 65.7 us | 178.4 us | 11.2 us |
| telemetry | 43 KB | 99.6 us | 222.6 us | 104.2 us |
| strings | 43 KB | 95.7 us | 144.7 us | 12.3 us |
| event | 27 KB | 41.0 us | 82.3 us | 5.7 us |

The middle column is what reading the same document costs if you route
it through `loads` and pick fields off `Value` by hand. That is the
right tool when you are exploring a document, and the wrong one when
you already know its shape.

Float formatting uses Schubfach (`json/dtoa.mojo`): shortest
round-trip decimal output with 128-bit cached powers of 10 and zero
fallback, paired with 2-digit table integer formatting and SIMD
string-escape scanning in `JsonWriter`; see
[`docs/performance.md`](./docs/performance.md).

#### Building a `Value` tree

Tree construction is linear, but each `set` / `append` deep-copies the
subtree it is given unless you hand over ownership. For large trees,
transfer with `^`:

```mojo
var items = Value.array()
for it in rows:
    items.append(build_row(it))   # temporary: moved, no copy
o.set("items", items^)            # named local: `^` avoids a deep copy
```

Reproduce with `pixi run -e dev bench-build`.

Bench binaries are built with `mojo build -D ASSERT=none` so the Mojo stdlib's safety asserts are stripped, matching simdjson C++'s `-O3` posture for apples-to-apples comparison. `pixi run -e dev bench-cpu` and `bench-gpu` already pass this flag; the default `ASSERT=safe` build keeps the asserts in for development and costs ~20-37% on these workloads.

```bash
pixi run -e dev download-twitter-large                                # optional: cuJSON dataset
pixi run -e dev bench-cpu                                             # twitter.json
pixi run -e dev bench-cpu benchmark/datasets/citm_catalog.json
pixi run -e gpu bench-gpu benchmark/datasets/twitter_large_record.json
pixi run -e dev bench-gpu-apple                                       # Apple Metal sweep
```

> Apple Metal users on Xcode 26.x: if `bench-gpu` errors with `Metal Compiler failed to compile metallib`, run `xcodebuild -downloadComponent MetalToolchain` once to register the toolchain. See [the Apple developer thread](https://developer.apple.com/forums/thread/802155) for context.

## Development

```bash
git clone https://github.com/ehsanmok/json.git && cd json
pixi install                  # default env: tests, examples, library
pixi install -e dev           # adds mojodoc, pre-commit, dataset downloader
```

The project uses four pixi environments:

| Env | Adds | What it unlocks |
|---|---|---|
| `default` | nothing | `tests`, `tests-cpu`, `tests-e2e`, `examples` |
| `gpu` | max-core | `tests-gpu`, `tests-all`, `bench-gpu`, `bench-gpu-apple` |
| `dev` | gpu, plus mojodoc, pre-commit, gdown, sysroot pin, gxx | `format`, `format-check`, `docs`, `bench-cpu`, `tests-asan`, `download-*` |
| `fuzz` | mozz on top of `dev` | `fuzz-loads`, `fuzz-simdjson`, `fuzz-value-access`, `fuzz-jsonpath`, `fuzz-ndjson`, `fuzz-all` |

Common tasks (run with `pixi run [-e <env>] <task>`):

| Task | Env | What it does |
|---|---|---|
| `tests` | default | Full unit + integration suite plus every example under [`examples/`](./examples/) |
| `tests-cpu` / `tests-e2e` | default | CPU suites |
| `tests-gpu` | gpu | GPU suite |
| `tests-asan` | dev | LLVM AddressSanitizer over the FFI and tape boundaries (Linux), see [`pixi.toml`](./pixi.toml) |
| `format-check` / `format` | dev | `mojo format` over `json`, `tests`, `benchmark/mojo` |
| `docs` / `docs-build` | dev | mojodoc v0.3.0 site (guides in `docs/`, API reference, and `llms.txt`) |
| `bench-cpu` | dev | CPU benchmark |
| `bench-gpu` / `bench-gpu-apple` | gpu | GPU benchmarks |
| `fuzz-all` | fuzz | Every mozz harness back-to-back (parser, simdjson FFI, Value access, JSONPath, NDJSON). See [`fuzz/`](./fuzz/) and the `[feature.fuzz.tasks]` block in [`pixi.toml`](./pixi.toml). |

The full task list, including every per-example and per-fuzz target, is in [`pixi.toml`](./pixi.toml).

## License

`json` is [MIT](./LICENSE). What it builds against is not all under the same terms, so the full picture:

| Component | Terms | Where to read them |
|---|---|---|
| `json` | MIT | [`LICENSE`](./LICENSE) |
| Mojo toolchain | The compiler and standard library sources are Apache-2.0 with LLVM Exceptions. The `mojo` and `mojo-compiler` conda packages you actually install still declare `LicenseRef-Modular-Proprietary` and ship the MAX License Terms. | `info/licenses/LICENSE` inside the installed package |
| simdjson | Apache-2.0. `libsimdjson_wrapper.so`, which this package builds and ships, links it. | [`NOTICE`](./NOTICE) |
| MAX (`max-core`) | [MAX License](https://www.modular.com/legal/max-license), not an open-source licence. Needed only for the GPU path, never installed by depending on `json`. | [`json/gpu/LICENSE-GPU.md`](./json/gpu/LICENSE-GPU.md) |

The published package declares `mojo` and `simdjson` as dependencies and `max-core` only as a constraint, so installing `json` brings in nothing under the MAX License.
