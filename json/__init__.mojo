"""High-performance JSON for Mojo.

- **Python-like API:** `loads`, `dumps`, `load`, `dump`.
- **Pure Mojo, zero FFI on the hot path.** The default CPU parser is
  a 64-byte branchless SIMD two-pass walker (PSHUFB-style classifier,
  hardware CLMUL prefix-XOR escape tracking, and fused UTF-8 validation)
  that emits a packed `Document` tape with an exact 0-ULP Eisel-Lemire
  float parser. The simdjson FFI shim is opt-in via
  `target='cpu-simdjson'`.
- **Three CPU read paths over one model.** Use `loads` + `Value` for
  DOM navigation and copy-on-write mutation (`doc.set_at("/a/b", v)`),
  `parse_document` + `ValueRef` for borrowed tape traversal with zero
  refcount traffic and `string_span()` zero-copy reads, or `on_demand`
  / `on_demand_ndjson` for zero-tape scanning with chained indexing,
  RFC 6901 JSON Pointer (`at` / `try_at`), and `.decode[T]()`.
- **GPU acceleration.** `json.gpu.loads[target="gpu"]` runs natively on NVIDIA, AMD,
  and Apple Metal under one lean pipeline (fused structural-bitmap
  kernel plus positions-only stream compaction). Only worth it for
  files >100 MB on discrete cards.
- **Reflection serde with zero-copy views.** `serialize_json(struct)`
  and `deserialize_json[T](json)` walk struct fields at compile time;
  override one type with `JsonSerializable` / `JsonDeserializable`
  without abandoning reflection for the rest. Both serialization and
  deserialization cover the scalars (including every sized integer
  width), `Optional`, `Dict[String, T]`, and lists of anything --
  scalars, nested lists, and structs. Use `BorrowedStr` +
  `deserialize_json_borrowed` to borrow unescaped strings straight from
  the input buffer, and `JsonStr`, `JsonSlice`, `JsonRef`,
  `JsonMappedSlice`, `JsonIndexedArray`, or `ValidatedRawJson` for
  zero-copy serialization directly into `JsonWriter`.
- **RFC-compliant queries.** JSONPath (RFC 9535), JSON Patch
  (RFC 6902), JSON Merge Patch (RFC 7396), JSON Schema validation.
- **A writer for the hot path.** `JsonWriter` is the buffered byte sink
  every serializer emits into (backed by Schubfach shortest round-trip
  `dtoa` and SIMD escape scanning), and is public: when the shape is
  known ahead of time, writing into it directly is the fastest route
  out.

See the [API reference](https://ehsanmok.github.io/json/) for the
full public surface; benchmark numbers and the `pixi` task list
live in the project [README](https://github.com/ehsanmok/json#readme).

```mojo
from json import loads, dumps, load, dump

var data = loads('{"name": "Alice", "scores": [95, 87, 92]}')
print(data["name"].string_value())      # Alice
print(data["scores"][0].int_value())    # 95

var doc = Value.object()                # build from scratch
doc.set("name", Value("Ada"))
var scores = Value.array()
scores.append(Value(95))
doc.set("scores", scores)

var fast = loads[target="cpu-simdjson"]('{"x": 1}')   # simdjson FFI

# GPU parsing is opt-in: it needs `max-core`, which is under the
# Modular Community License. See `json/gpu/LICENSE-GPU.md`.
from json.gpu import load
var big = load[target="gpu"]("huge.json")             # GPU (>100 MB)

print(dumps(data, indent="  "))         # pretty print
```

Notes:
- `Value` holds either a tape-backed view over a `Document` (what the
  parsers return) or an owned tree (what the constructors and
  `Value.object()` / `Value.array()` return, and what a parsed value
  becomes on first mutation). Which one is an implementation detail:
  the whole API behaves identically either way. Building a tree with
  `set` / `append` is O(1) amortized per node, and scalars and empty
  containers allocate nothing.
- The default CPU parser is the two-pass stage 1 + stage 2 walker
  (`json.cpu.parse_cpu_native_tape`).
- `json.gpu.loads[target="gpu"]` emits a raw structural bitmap on the GPU
  and applies the in-string filter on the CPU side in
  `gpu/tape_adapter.mojo`, so NVIDIA / AMD / Apple Metal share one
  pipeline.
- Typed NDJSON file load: `load[format='ndjson'](path) -> List[Value]`.
- Configured parsing / serialisation use the two-arg overloads:
  `loads(s, config)` and `dumps(v, config)`.
"""

# Core API.
from .parser import Parser, loads, load, parse_document
from .document import Document
from .serialize import dumps, dump
from .config import ParserConfig, SerializerConfig
from .ijson import (
    check_ijson,
    check_no_unpaired_surrogates,
    check_unique_member_names,
)

# Value type.
from .value import (
    ArrayIndexMap,
    Null,
    Value,
    ValueRef,
    ValueRefArrayIter,
    ValueRefItemsIter,
    ValueArrayIter,
    ValueItemsIter,
    ValueKeysIter,
    ValueValuesIter,
    write_value,
)

# Manual ser/de traits.
from .serialize import to_json_value, to_json_string, Serializable, serialize
from .deserialize import (
    get_string,
    get_int,
    get_bool,
    get_float,
    Deserializable,
    deserialize,
)

# Reflection serde (zero boilerplate).
from .reflection import (
    BorrowedStr,
    serialize_json,
    serialize_json_into,
    serialize_value,
    deserialize_json,
    deserialize_json_borrowed,
    deserialize_value,
    try_deserialize_json,
    JsonWriteable,
    JsonStr,
    JsonSlice,
    JsonRef,
    JsonItemWriter,
    JsonMappedSlice,
    JsonIndexWriter,
    JsonIndexedArray,
    RawJson,
    ValidatedRawJson,
    ValidatedStringArray,
    JsonSerializable,
    JsonDeserializable,
)

# RFCs and queries.
from .patch import apply_patch, merge_patch, create_merge_patch
from .pointer import (
    array_index,
    build_pointer,
    escape_token,
    parse_pointer,
)
from .jsonpath import JSONPath, jsonpath_query, jsonpath_one
from .schema import (
    FormatAnnotation,
    Schema,
    ValidationError,
    ValidationResult,
    is_valid,
    validate,
)

# Streaming/lazy/on-demand parsing (CPU only).
from .lazy import LazyValue
from .ondemand import (
    OnDemandArray,
    OnDemandArrayIter,
    OnDemandDocument,
    OnDemandField,
    OnDemandNDJSONIter,
    OnDemandObject,
    OnDemandObjectIter,
    OnDemandRef,
    OnDemandValue,
    on_demand,
    on_demand_ndjson,
)
from .streaming import StreamingParser, ArrayStreamingParser

# Byte-level serialization sink.
from .reader import (
    JsonReader,
    write_validated_json,
    write_validated_string_array,
)
from .writer import JsonWriter
