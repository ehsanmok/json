---
title: Performance
section: Internals
order: 2
summary: Head-to-head CPU benchmarks vs native C++ simdjson, GPU benchmarks vs cuJSON, and key optimization techniques.
---

# Performance Deep Dive

This document explains why json is faster than existing parsers and the key optimizations that make it possible.

## GPU: lean pipeline across NVIDIA / AMD / Apple

On NVIDIA B200 with 804 MB `twitter_large_record.json` (same lean
pipeline runs on AMD MI355X and Apple Metal):

| Parser | Throughput | Time | Notes |
|--------|------------|------|---|
| cuJSON (CUDA C++) | 3.6 GB/s | 236 ms | baseline |
| **json GPU (pinned wall-clock)** | **~7.8 GB/s** | **~108 ms** | what `bench-gpu` reports |

*Based on warmed-up runs (3 + 100). Reproduce with `pixi run -e dev
bench-gpu benchmark/datasets/twitter_large_record.json`; pass
`--debug-timing` for the per-phase breakdown.*

## Key Optimizations

| Optimization | Impact | Description |
|--------------|--------|-------------|
| **GPU Stream Compaction** | 🔥 **Main speedup** | Reduces D2H transfer from ~160 MB to ~4 MB of position indices |
| **Pinned Memory** | H2D: ~15 ms | Uses `HostBuffer` for fast host-to-device transfer |
| **Lean pipeline** | unifies all backends | One fused kernel + positions-only stream compaction. No popcount + hierarchical prefix-sum cascade (the in-string mask is applied CPU-side by the tape adapter, byte-by-byte), no `pair_pos` array (the tape adapter does not need bracket pairs), no `char_types` companion stream out of the GPU. Same pipeline on NVIDIA, AMD, and Apple Metal. |
| **Fused Kernel** | Lower overhead | Single kernel emits both the `{}[]:,` structural bitmap and the `{}[]` open-close bitmap. |

## Why json is Faster: The Stream Compaction Advantage

### The Problem with cuJSON

cuJSON transfers **all structural character data** back to CPU:

- Input: 804MB JSON file
- Structural chars: ~58% of input = **465MB transfer**
- D2H time: **~160ms** (bottleneck)

### json's Solution

json uses **GPU stream compaction** to extract only position indices:

- Input: 804MB JSON file
- Position array: ~1 million positions × 4 bytes = **4MB transfer**
- D2H time: **minimal** (116x smaller data transfer)

This is the primary reason for the 2x overall speedup.

## Detailed Timing Breakdown

### cuJSON Pipeline (~236ms total)

```
cuJSON breakdown (average):
├─ H2D transfer:       ~15 ms   (804MB → GPU)
├─ Validation:          ~2 ms   (GPU)
├─ Tokenization:        ~6 ms   (GPU)
├─ Parser:              ~2 ms   (GPU)
└─ D2H transfer:      ~160 ms   (465MB → CPU, bottleneck)
────────────────────────────────
TOTAL:                ~236 ms
Throughput:           3.6 GB/s
```

### json GPU Pipeline (~108 ms total, lean)

```
json pinned breakdown (B200):
├─ H2D + alloc:       ~15 ms   (804 MB → GPU, pinned memory + buffer alloc)
├─ Fused kernel:       ~1 ms   ({}[]:,/{}[]  bitmaps in one launch)
└─ Stream compact + D2H: ~92 ms (popcount + block prefix sum + scatter + positions D2H)
────────────────────────────────
TOTAL:               ~108 ms
Throughput:           ~7.8 GB/s (pinned wall-clock)
```

There is no GPU-side in-string mask and no CPU bracket-matching
pass. The tape adapter walks the byte stream once to apply the
escape state machine and stage 2 directly consumes
`gpu_result.structural`; `pair_pos` is left as a placeholder for
legacy iterator ABI compatibility.

## Architecture Comparison

| Aspect | cuJSON | json |
|--------|--------|--------|
| **Input memory** | Pinned (cudaMallocHost) | Pinned (HostBuffer) |
| **H2D transfer** | ✓ (15 ms) | ✓ (15 ms) |
| **GPU kernels** | Validation + Tokenization | Single fused kernel emits `{}[]:,` + `{}[]` bitmaps |
| **Position extraction** | ❌ (transfers all data) | ✅ **GPU stream compaction (positions only)** |
| **D2H transfer** | 465 MB (~160 ms) | 4 MB (~15 ms) |
| **Bracket / pair-match** | GPU (Parser kernel) | not done -- the tape adapter walks the byte stream once on the CPU and does not need a `pair_pos` array |

## Performance Metrics Explained

`pixi run bench-gpu` reports a single `std.benchmark.Bench` table with
four rows so you can see where time goes across the pipeline:

| Row | What It Includes | Use Case |
|-----|------------------|----------|
| **from host bytes: memcpy + parse (wall-clock)** | host→pinned memcpy + `parse_json_gpu_from_pinned` | Realistic "bytes in memory → parsed" cost |
| **parse_json_gpu_from_pinned (pinned, wall-clock)** | H2D + GPU kernels + stream compaction + D2H + CPU bracket matching | Apples-to-apples comparison with cuJSON (both assume pinned input) |
| **parse_json_gpu_from_pinned (device-only)** | Same call, timed via `DeviceContext.execution_time` (CUDA events) | Pure device-queue time, excludes host-side CPU post-processing |
| **loads[target='gpu'] (from json.gpu)** | Everything + `Value` tree construction on CPU | Real-world application performance |

### Why Four Rows?

1. **Pinned wall-clock (~108 ms, ~7.8 GB/s):** apples-to-apples with cuJSON
   (both assume pinned input). This is the headline GPU-parse number.
2. **Pinned device-only (~107 ms, ~7.9 GB/s):** timed via
   `DeviceContext.execution_time` (CUDA events). Use this to compare
   against kernel-only timings from other frameworks.
3. **from host bytes (~240 ms, ~3.5 GB/s):** adds the realistic
   host→pinned memcpy (~130 ms for 804 MB on DDR5).
4. **Full `loads[target='gpu'] (from json.gpu)` (~4.4 s, ~0.19 GB/s):** adds the
   CPU-bound tape adapter and `Value` tree construction over 66M
   structurals on top of everything.

Pass `--debug-timing` to get a per-phase breakdown (H2D, GPU kernels,
position extraction, bracket matching, total) printed alongside the
summary table:

```bash
pixi run bench-gpu -- --debug-timing benchmark/datasets/twitter_large_record.json
```

## Benchmark Results

### GPU Performance

GPU benchmarks are only meaningful for large files (>100 MB). For
smaller files, GPU launch overhead dominates and the results are
not representative.

804 MB `twitter_large_record.json`:

| Platform | Throughput | Pipeline |
|---|---:|---|
| AMD MI355X | 13 GB/s | lean (single-shot) |
| NVIDIA B200 | ~7.8 GB/s | lean (single-shot, pinned wall-clock) |
| Apple M3 Pro | 3.1 GB/s | lean Metal (chunked at 64 MB) |

All backends run the same lean pipeline: one fused kernel + a
positions-only stream-compaction extract. The GPU does not build an
in-string mask and does not produce a `char_types` companion stream
(which would have been a ~66 MB D2H copy on `twitter_large_record`).
`gpu/tape_adapter.mojo` walks the byte stream once on the CPU to
apply the escape state machine and feeds stage 2 of the CPU pipeline
to construct the tape -- the same stage 2 the CPU-only path uses.

## Typed serde

`serialize_json` and `deserialize_json` go straight between a struct
and JSON bytes. Reading in particular used to go the long way round --
parse into a tape-backed `Document`, wrap it in `Value`, walk that --
so decoding built a whole document representation that was discarded
one field later, took an atomic refcount touch per field access, and
allocated a `String` for every object key merely to compare it against
a field name.

`json/reader.mojo` is a forward byte cursor that writes each value into
its final address. `loads` is unchanged and still produces a
`Document`, because navigating a document and decoding one into known
types are different jobs.

### Numbers

Five record shapes, 100 records each, median of seven calibrated
batches, x86 host, `-D ASSERT=none`. Reproduce with
`pixi run -e dev bench-serde`.

| Shape | Bytes | `deserialize_json` | `loads` + `Value` walk | `serialize_json` | `dumps` |
|---|---:|---:|---:|---:|---:|
| message | 16 KB | 15.1 us | 45.2 us | 5.4 us | 14.2 us |
| document | 47 KB | 65.7 us | 178.4 us | 11.2 us | 53.9 us |
| telemetry | 43 KB | 99.6 us | 222.6 us | 104.2 us | 131.3 us |
| strings | 43 KB | 95.7 us | 144.7 us | 12.3 us | 36.1 us |
| event | 27 KB | 41.0 us | 82.3 us | 5.7 us | 25.5 us |

### What the read path costs, and what it stopped costing

Before this work the cost was about 34 ns per token on every shape,
regardless of what the tokens were. That flatness was the tell: it was
fixed per-token overhead, not work proportional to the data. It is now
about 15 ns per token on the document shape. In order of effect:

1. **A list is sized once, not grown from nothing.** `List` doubles
   from capacity zero, so an eight-element array cost four allocations
   and three copies; filling one that way measured 195 ns against 51 ns
   with the capacity right to begin with. JSON does not announce an
   array's length, so eight is reserved on the first element and
   `append` doubles from there.
2. **Short integers skip the full number scanner.** Reaching a value
   through the scanner cost four outlined calls, a vector peek for an
   eight-digit block a short integer never has, and a forty-eight byte
   token to unpack. `read_int` now commits when it has itself
   established the whole token -- optional minus, leading digit in
   1-9, at most eighteen digits, a terminator that cannot continue a
   number -- and defers everything else to the scanner, which stays
   the only authority on the grammar and its messages.
3. **A string is scanned once.** Finding the closing quote and
   classifying the body were separate passes, and the second only
   vectorizes at sixteen bytes, which real keys and values are not.
   They are fused; the flags are masked to the bytes before the quote,
   without which a control character in the *next* token would be
   attributed to this string.
4. **Each byte between members is looked at once.** `next_member` ran
   the whitespace scan three times per member from positions where
   nothing had been consumed.
5. **A number's digits are accumulated while being validated**, rather
   than walked once for the grammar and again for the value.
6. **Field names are matched at compile time**, with the reader passed
   immutably so the unrolled match loop does not reload its state after
   every candidate.

### Shortest round-trip float formatting (Schubfach `dtoa`)

Writing floats is still the heaviest scalar operation on telemetry-like
workloads (32 floats per record), but `v0.5.0` replaced the older
Grisu2 implementation with **Schubfach** (`json/dtoa.mojo`):

1. **Exact shortest round-trip with zero fallback.** Schubfach scales
   the IEEE-754 mantissa by a single 128-bit cached power of 10
   (`pow10` table), tests at most two candidate intervals, and always
   produces the shortest decimal representation that rounds back to
   the exact `Float64` bit pattern -- no multi-precision Dragonbox/bignum
   fallback path is needed.
2. **2-digit table emission.** Both `dtoa.mojo` and `JsonWriter`'s
   integer formatter emit digits two at a time from a 200-byte lookup
   table, halving division/modulo work on every number.
3. **SIMD string-escape scanning in `JsonWriter`.** `write_string`
   scans 16/32 bytes at a time for quotes, backslashes, and control
   characters (`< 0x20`), copying clean chunks directly into the
   writer's byte buffer with a single `memcpy`.

### Zero-copy reflection read/write views

For workloads that want to avoid per-string heap allocations even on
typed structs:

- **Read side:** `BorrowedStr[origin]` + `deserialize_json_borrowed`
  borrows unescaped JSON string fields directly as slices into the
  input `Span[UInt8, origin]`, allocating an owned `String` only when
  a field actually contains backslash escapes.
- **Write side:** `JsonStr`, `JsonSlice`, `JsonRef`, `JsonMappedSlice`,
  `JsonIndexedArray`, and `ValidatedRawJson` let callers serialize
  existing buffers directly through `JsonWriter` without copying into
  intermediate owned structs or `List[String]`s.

## CPU Performance

json exposes three CPU read paths backed by the same SIMD primitives:

1. **`loads(target='cpu')` + `Value`** -- pure-Mojo two-pass parser
   emitting a packed `Document` tape wrapped in an `ArcPointer`-shared
   `Value` view. Best for general DOM navigation, JSONPath/Patch/Schema,
   and copy-on-write mutation (`doc.set_at("/a/b", v)`).
2. **`parse_document` + `ValueRef`** -- parses into the same `Document`
   tape and traverses via borrowed `ValueRef[origin]` handles with zero
   `ArcPointer` refcount traffic and zero-copy `string_span()` reads.
3. **`on_demand` / `on_demand_ndjson`** -- zero-tape forward cursor
   over raw UTF-8 bytes with chained indexing, RFC 6901 JSON Pointer
   (`at` / `try_at`), and `.decode[T]()` into reflection structs.

SIMD stage 1 is the default; opt into the scalar oracle with
`parse_cpu_native_tape[force_scalar=True]` (used for differential
fuzzing and stage-1 equivalence tests). The GPU pipeline emits the
same `Document` shape, so CPU and GPU share one DOM representation.

### Benchmark methodology

`pixi run -e dev bench-cpu <file>` reports the same `simdjson` C++
parser as the reference, then the Mojo parser, both under the same
protocol:

* **3 warmup + 100 measured iterations** per workload.
* Throughput reported as **min-time-derived GB/s** (matches the
  upstream simdjson convention).
* Mojo's parser consumes its input by value, so the bench loop
  pre-builds a `List[String]` of independent copies outside the
  timed region. The simdjson side reuses one buffer because its
  parser does not consume the input.
* Mojo bench binaries are built with `mojo build -D ASSERT=none`,
  which strips the Mojo stdlib's safety asserts (the default
  `ASSERT=safe` keeps them in for development). This matches
  simdjson C++'s `-O3` posture; running with the default
  `ASSERT=safe` build is roughly 20-37% slower on these workloads
  and is not an apples-to-apples comparison. `pixi run -e dev
  bench-cpu` already wires the flag in.

Four workloads:

* **`parse_only`** -- `loads(...)` and peek the root tag. Measures
  full two-pass DOM parse cost in isolation.
* **`parse_trav_ref`** -- `parse_document(...)` + recursively visit
  every leaf via `ValueRef` (`string_span()` / scalar getters). Measures
  full DOM parse + traversal with zero refcount overhead.
* **`ondemand_find`** -- `on_demand(...)` zero-tape cursor scan over
  the document.
* **`parse_traverse`** -- `loads(...)` + recursively visit every leaf
  via the `ArcPointer`-backed `Value` API (`array_items` /
  `object_items` / `*_value`).

### Numbers (Sapphire Rapids x86 host, `-D ASSERT=none`, min-time GB/s)

Head-to-head comparison via `pixi run -e dev bench-cpu <file>` (3 warmup + 100 measured iterations):

| Corpus | Size | Workload | Before | After (Mojo native) | Native `simdjson` (`icelake` AVX-512) |
|---|---:|---|---:|---:|---:|
| `twitter.json` | 616 KB | `parse_only` (stateless) | 0.397 ms / 1.59 GB/s | **0.245 ms / 2.58 GB/s** (+62%) | — |
| `twitter.json` | 616 KB | `parser_parse` (reusable `Parser`) | — | **0.237 ms / 2.66 GB/s** (+67%) | 0.122 ms / 5.19 GB/s |
| `twitter.json` | 616 KB | `parse_trav_ref` / `parser_trav` | 0.435 ms / 1.45 GB/s | **0.279 ms / 2.27 GB/s** (+56%) | 0.176 ms / 3.59 GB/s |
| `twitter.json` | 616 KB | `ondemand_find` / `parser_ondem` | 0.372 ms / 1.69 GB/s | **0.191 ms / 3.30 GB/s** (+95%) | 0.097 ms / 6.52 GB/s |
| `citm_catalog.json` | 1.7 MB | `parser_parse` (reusable `Parser`) | 0.758 ms / 2.28 GB/s (stateless) | **0.611 ms / 2.83 GB/s** (+24%) | 0.334 ms / 5.17 GB/s |
| `citm_catalog.json` | 1.7 MB | `parse_trav_ref` / `parser_trav` | 0.884 ms / 1.94 GB/s | **0.742 ms / 2.33 GB/s** (+20%) | 0.510 ms / 3.39 GB/s |
| `citm_catalog.json` | 1.7 MB | `ondemand_find` / `parser_ondem` | 0.753 ms / 2.29 GB/s | **0.448 ms / 3.86 GB/s** (+68%) | 0.253 ms / 6.83 GB/s |

* Isolated Stage-1 SIMD throughput (reusable index): **5.62 GB/s** on `twitter.json` and **6.28 GB/s** on `citm_catalog.json`.
* `parser_trav` (`Parser.parse` + `ValueRef` full-tree walk) reaches **~63–69% of native AVX-512 C++ `simdjson` `parse_traverse`** throughput in pure Mojo.
* `parse_traverse` pays per-node `ArcPointer` refcount and `String`
  materialization when walking through owned `Value` handles; switching
  hot read loops to `Parser` / `parse_document` + `ValueRef` (or `Value.string_span()`)
  recovers ~3–3.5x end-to-end throughput.
* simdjson's `target='cpu-simdjson'` FFI shim is intentionally not
  in this table; the FFI marshalling cost dominates and it has not
  been competitive with the native Mojo path for several releases.
  The simdjson C++ reference baseline is reproducible via
  `pixi run -e dev bench-cpu <file>`, which runs the simdjson C++
  binary first and then the Mojo parser under the same protocol.

### Key CPU optimizations

Stage 1 (structural indexing, UTF-8 validation, escape tracking):

1. **PSHUFB nibble classifier + parallel direct quote/backslash compares** --
   two `SIMD._dynamic_shuffle` lookups classify `{ } [ ] : ,` and whitespace
   while `chunk.eq(0x22)` and `chunk.eq(0x5C)` run in parallel with zero
   dependency on the shuffle chain.
2. **Hardware CLMUL prefix-XOR (`json/cpu/simd_clmul.mojo`)** --
   uses x86 `pclmulqdq` (`llvm.x86.pclmulqdq`) and ARM64 `pmull`
   (`llvm.aarch64.neon.pmull64`) to compute the 64-bit in-string mask
   in a single instruction, with a portable 6-shift fallback on other
   targets.
3. **AVX-512 `vpcompressd` bit-flattening** -- uses
   `llvm.x86.avx512.mask.compress.v16i32` (4×16 lanes, persistent
   register base offset) on AVX-512 hosts and an 8-wide unrolled
   branchless `tzcnt` loop on AVX2/NEON, running the 64-byte loop
   completely branchlessly.
4. **Fused SIMD UTF-8 validation, escape flags, and sentinel padding** --
   validates UTF-8 (ASCII fast skip), detects control chars and unclosed
   strings, stamps `POS_HAS_ESCAPE` on escaped quotes, and appends 4
   sentinel slots past `out_len` in one pass.

Stage 2 (zero-rescan tape emission, flat arena & number parsing):

5. **Compile-time specialized `clean_doc` walker & pre-sized buffers** --
   `_walk_fused_impl[clean_doc: Bool]` eliminates runtime clean-doc branches,
   pre-sizes `doc.tape`, `headers_scratch`, and the raw-pointer `_Frame`
   stack to remove inner-loop capacity checks, and eliminates double loads
   across `,` -> object-key transitions.
6. **Zero-copy clean strings + flat `unescaped_buf` arena** --
   clean strings/keys slice `Document.input` directly (`TAPE_TAG_STRING` /
   `TAPE_TAG_KEY_INLINE`), while escaped strings/keys unescape in a single
   SIMD pass (`validate_and_unescape_into`) straight into `Document.unescaped_buf`
   (`TAPE_TAG_STRING_ARENA` / `TAPE_TAG_KEY_ARENA`) with zero per-string
   heap allocations.
7. **Exact 0-ULP Eisel-Lemire float parser (`json/cpu/number_parse.mojo`,
   `json/cpu/pow5_table.mojo`)** -- parses IEEE-754 `Float64` values in
   pure Mojo using a 128-bit `pow5` lookup table with an exact
   big-integer fallback for the rare halfway boundary cases, avoiding
   `atof` and temporary string allocations on the hot path.
8. **SWAR 8-digit integer parser & inline delimiter checks** -- 8 ASCII
   digit bytes loaded as a `SIMD[UInt8, 8]`, multiplied by a power-of-10
   vector, reduced with a single `reduce_add`, plus fast inline checks
   for `,` / `}` / `]` to skip structural-index reloads on dense scalars.
9. **Reusable `Parser` workspace & Stage-1 indexed On-Demand** --
   `Parser` reuses Stage-1, tape, scratch, stack, and arena allocations
   across calls; `on_demand` / `Parser.iterate` skip unwanted containers
   via a branchless dual-counter walk over the Stage-1 structural index.

### Remaining opportunities to close the gap to AVX-512 C++ `simdjson`

1. **Single-position string indexing** -- `simdjson` emits only the opening
   quote per string (reducing Stage-1 output volume by ~35% on string-heavy
   corpora like `twitter.json`).
2. **Padded input buffers (`SIMDJSON_PADDING`)** -- guaranteeing 64
   readable trailing padding bytes would eliminate tail bounds checks
   in Stage 1, Stage 2, and `OnDemand` scalar loops.

## When to Use GPU vs CPU

| File Size | Recommended Backend | Reason |
|-----------|---------------------|--------|
| < 1 MB | **CPU (simdjson)** | GPU launch overhead dominates |
| 1-100 MB | **CPU or GPU** | Comparable performance |
| > 100 MB | **GPU** | 2x faster than cuJSON, 3-5x faster than CPU |

## Optimization Techniques

### 1. GPU Stream Compaction

**Problem:** After identifying structural characters on GPU, we need their positions on CPU for bracket matching.

**Naive approach:** Transfer entire structural character bitmap (58% of input size)

**Optimized approach:**
1. Create position bitmap on GPU
2. Use parallel prefix sum to compute output positions
3. Compact positions into dense array on GPU
4. Transfer only compact position array to CPU

**Result:** 116x reduction in D2H transfer size (465MB → 4MB)

### 2. Pinned Memory

Using `HostBuffer` (pinned memory) for H2D transfers:

- Pinned: ~15ms for 804MB
- Pageable: ~110ms for 804MB
- **Speedup:** 7.3x faster

### 3. Block-level Prefix Sums (stream compaction)

The positions-only stream compaction needs an exclusive prefix sum
over per-word popcounts so each thread knows where to scatter its
positions:

1. Each block computes a local prefix sum using `block.prefix_sum`.
2. Block totals are propagated up the hierarchy and added back into
   per-block prefixes.
3. Single-pass algorithm, minimal synchronization.

### 4. Fused Kernel

A single kernel walks 32 input bytes per thread and emits two
32-bit-per-thread bitmaps:

- The raw `{}[]:,` structural bitmap consumed by stream compaction.
- The `{}[]` open-close bitmap (reserved for downstream use).

In-string detection lives on the CPU side
(`gpu/tape_adapter._result_to_index`), where the same byte walk that
stage 2 already needs runs the correct escape state machine.

### 5. Minimize Memory Allocations

- Pre-allocate GPU buffers based on input size
- Reuse `DeviceContext` across operations
- Use `String(unsafe_from_utf8=bytes^)` for bulk string construction

### 6. Hybrid GPU/CPU Pipeline

- **GPU:** parallel bitmap operations + stream compaction.
- **CPU:** the escape state machine + tape construction in the
  existing stage 2 pass.
- **Key insight:** keep the GPU on the work it parallelises well
  (structural classification + scatter), and let the CPU handle
  byte-by-byte state that doesn't parallelise cleanly inside a
  single 32-byte chunk.

## Performance Variance

GPU performance can vary between runs due to:

- **Cold-start overhead:** First GPU run ~200ms slower (GPU initialization)
- **Thermal throttling:** GPU frequency varies with temperature
- **Scheduling:** CUDA stream scheduling can introduce variance

**Solution:** Always measure with warm-up runs and report averages.

## Future Optimizations

Potential improvements for even better performance:

1. **Apple UMA-aware single-buffer pipeline:** drop the H2D leg on
   unified-memory hosts by writing directly into a unified-memory
   `DeviceBuffer`.
2. **Multi-GPU / multi-stream overlap:** launch the next chunk's
   H2D while the previous chunk's kernel runs.
3. **Streaming parser:** Process chunks as they arrive.
4. **Zero-copy Value tree:** Build tree directly on GPU memory.

## Benchmark Reproducibility

All benchmarks are reproducible using pinned git submodules:

```bash
# Clone the repo
git clone https://github.com/ehsanmok/json.git && cd json

# Clone cuJSON (optional, for the head-to-head benchmark)
cd benchmark && git clone https://github.com/AutomataLab/cuJSON.git && cd ..

# Build comparison benchmark (lives in the dev feature)
pixi run -e dev build-cujson

# Run benchmarks
pixi run bench-gpu-cujson benchmark/datasets/twitter_large_record.json
```

See [benchmark/readme.md](../benchmark/readme.md) for complete setup instructions.

## Hardware Requirements

- **GPU:** NVIDIA (CUDA 7.0+, tested on B200, H100, A100), AMD (ROCm 6+, tested on MI355X), or Apple Silicon (Metal, tested on M3 Pro).
- **CUDA:** Latest CUDA toolkit (for NVIDIA).
- **Apple Metal:** Xcode with Metal Toolchain registered. On Xcode 26.x, run `xcodebuild -downloadComponent MetalToolchain` once if `mojo build` reports `Metal Compiler failed to compile metallib`.
- **Memory:** At least 2x your largest JSON file size (for GPU buffers).

## References

- [simdjson](https://github.com/simdjson/simdjson) - CPU JSON parser
- [cuJSON](https://github.com/AutomataLab/cuJSON) - GPU JSON parser (baseline comparison)
- [GPU stream compaction](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back) - Decoupled look-back algorithm
