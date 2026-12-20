# json - JSON Parser
# Unified CPU/GPU parser with compile-time target and backend selection

from std.collections import List
from std.memory import ArcPointer, unsafe_memcpy

from .config import ParserConfig, preprocess_json
from .cpu import (
    SimdjsonTape,
    parse_bytes_to_document,
    parse_cpu_native_bytes,
    parse_cpu_native_tape,
    parse_two_pass_tape,
)
from .cpu.stage1 import parse_structural_simd_fused_into
from .cpu.stage1_scalar import StructuralIndex
from .cpu.stage2 import _Frame, parse_document_in_place
from .cpu.validate import first_invalid_utf8, is_valid_utf8
from .document import Document
from .errors import parse_error
from .ijson import check_no_unpaired_surrogates, check_unique_member_names
from .lazy import LazyValue
from .ndjson import _is_whitespace_only, _split_lines
from .ondemand import OnDemandRef, _stage1_err_flags
from .serialize import dumps
from .streaming import StreamingParser
from .unicode import unescape_json_string_span
from .value import Value, ValueRef, make_view_value


# =============================================================================
# CPU Parser (simdjson FFI)
# =============================================================================


def _parse_cpu_simdjson(s: String) raises -> Value:
    """Parse JSON using simdjson FFI backend, returning a tape-backed view.

    The simdjson DOM is walked once and translated into a `Document`.
    The root header is appended last so `Document.root()`'s
    "last entry is the root" invariant holds. The returned `Value`
    is a view over that document; callers see the same shape and
    accessor behaviour as the native Mojo tape parser
    (`parse_cpu_native_tape`).
    """
    var doc = SimdjsonTape().parse_to_document(s)
    var root_idx = doc.root()
    var arc = ArcPointer[Document](doc^)
    return make_view_value(arc, root_idx)


def parse_string_scalar(s: String, start: Int) raises -> Value:
    """Parse a string value."""
    var data = s.as_bytes()
    var n = len(data)
    var i = start + 1

    # Find end of string
    var end_idx = i
    var has_escapes = False
    while end_idx < n:
        var c = data[end_idx]
        if c == UInt8(ord("\\")):
            has_escapes = True
            end_idx += 2
            continue
        if c == 0x22:  # "
            break
        end_idx += 1

    # Fast path: no escapes
    if not has_escapes:
        return Value(String(String(unsafe_from_utf8=s.as_bytes()[i:end_idx])))

    # Slow path: handle escapes including \uXXXX. Span-based so the
    # entire input doesn't get copied into a List[UInt8] per string.
    var unescaped = unescape_json_string_span(data, i, end_idx)
    return Value(String(unsafe_from_utf8=unescaped))


def parse_number_scalar(s: String, start: Int) raises -> Value:
    """Parse a number value."""
    var data = s.as_bytes()
    var num_str = String()
    var is_float = False
    var i = start

    while i < len(data):
        var c = data[i]
        if (
            c == UInt8(ord("-"))
            or c == UInt8(ord("+"))
            or (c >= UInt8(ord("0")) and c <= UInt8(ord("9")))
        ):
            num_str += chr(Int(c))
        elif (
            c == UInt8(ord(".")) or c == UInt8(ord("e")) or c == UInt8(ord("E"))
        ):
            num_str += chr(Int(c))
            is_float = True
        else:
            break
        i += 1

    if is_float:
        return Value(atof(num_str))
    else:
        return Value(atol(num_str))


# =============================================================================
# Reusable Workspace Parser (DOM + On-Demand)
# =============================================================================


struct Parser(Movable):
    """Reusable JSON parser workspace (analogous to `simdjson::dom::parser`
    and `simdjson::ondemand::parser`).

    Owns pre-allocated Stage-1 (`StructuralIndex`), Stage-2 (`Document` tape,
    pools, `unescaped_buf`, `headers_scratch`, container stack) buffers and
    reuses their heap capacity across repeated `parse()` and `iterate()` calls
    with zero steady-state allocations.

    The `ValueRef` returned by `parse()` borrows `self`'s internal `Document`
    and remains valid until the next `parse()` call (enforced statically via
    Mojo origins). Likewise, the `OnDemandRef` returned by `iterate()` borrows
    both the caller's input bytes and `self`'s internal structural index.

    Example:
        ```mojo
        from json import Parser

        var parser = Parser()
        var root = parser.parse('{"name":"Ada","score":99}')
        print(root["name"].string_span(), root["score"].int_value())

        var raw = String('{"a":[1,2,3],"b":42}')
        var doc = parser.iterate(raw)
        print(doc["b"].as_int())
        ```
    """

    var _index: StructuralIndex
    var _doc: Document
    var _headers_scratch: List[UInt64]
    var _stack: List[_Frame]

    def __init__(out self):
        self._index = StructuralIndex()
        self._doc = Document()
        self._headers_scratch = List[UInt64]()
        self._stack = List[_Frame]()

    def parse(
        mut self, bytes: Span[UInt8, _], max_depth: Int = 0
    ) raises -> ValueRef[origin_of(self._doc)]:
        """Parse UTF-8 JSON bytes into `self`'s reusable DOM tape and return a
        zero-refcount `ValueRef` at the document root."""
        var n = len(bytes)
        self._doc.input.resize(unsafe_uninit_length=n)
        if n > 0:
            unsafe_memcpy(
                dest=self._doc.input.unsafe_ptr_mut(),
                src=bytes.unsafe_ptr(),
                count=n,
            )

        parse_structural_simd_fused_into(
            self._doc.input.as_bytes(), self._index
        )
        if self._index.has_invalid_utf8:
            var at = first_invalid_utf8(bytes, 0, n)
            self._doc.input.resize(unsafe_uninit_length=0)
            self._doc.clear_pools()
            raise parse_error("invalid UTF-8 in input", bytes, at)

        try:
            parse_document_in_place(
                self._index,
                self._doc,
                self._headers_scratch,
                self._stack,
                max_depth,
            )
        except e:
            self._doc.clear_pools()
            self._headers_scratch.shrink(0)
            self._stack.shrink(0)
            raise e^

        return self._doc.root_ref()

    @always_inline
    def parse(
        mut self, s: StringSpan[_], max_depth: Int = 0
    ) raises -> ValueRef[origin_of(self._doc)]:
        """Parse a `StringSpan` into `self`'s reusable DOM tape."""
        return self.parse(s.as_bytes(), max_depth=max_depth)

    def parse(
        mut self, var s: String, max_depth: Int = 0
    ) raises -> ValueRef[origin_of(self._doc)]:
        """Parse an owned `String` into `self`'s reusable DOM tape with zero
        input copy (pass `s^` to move without copying)."""
        self._doc.input = s^
        parse_structural_simd_fused_into(
            self._doc.input.as_bytes(), self._index
        )
        if self._index.has_invalid_utf8:
            var input_bytes = self._doc.input.as_bytes()
            var at = first_invalid_utf8(input_bytes, 0, len(input_bytes))
            var err = parse_error("invalid UTF-8 in input", input_bytes, at)
            self._doc.input.resize(unsafe_uninit_length=0)
            self._doc.clear_pools()
            raise err^

        try:
            parse_document_in_place(
                self._index,
                self._doc,
                self._headers_scratch,
                self._stack,
                max_depth,
            )
        except e:
            self._doc.clear_pools()
            self._headers_scratch.shrink(0)
            self._stack.shrink(0)
            raise e^

        return self._doc.root_ref()

    def iterate[
        o: ImmOrigin
    ](mut self, bytes: Span[UInt8, o]) -> OnDemandRef[
        o, origin_of(self._index.positions)
    ]:
        """Index UTF-8 JSON bytes in place and return a zero-allocation
        `OnDemandRef` reusing `self`'s Stage-1 structural index buffer."""
        parse_structural_simd_fused_into(bytes, self._index)
        var err_flags = _stage1_err_flags(self._index)
        return OnDemandRef[o, origin_of(self._index.positions)](
            bytes,
            Span[UInt32, origin_of(self._index.positions)](
                unsafe_ptr=self._index.positions.unsafe_ptr().unsafe_origin_cast[
                    origin_of(self._index.positions)
                ](),
                length=len(self._index.positions),
            ),
            err_flags,
            self._index.has_escape_flags,
        )

    @always_inline
    def iterate[
        o: ImmOrigin
    ](mut self, ref[o] s: String) -> OnDemandRef[
        o, origin_of(self._index.positions)
    ]:
        """Index a `String` in place for On-Demand access."""
        return self.iterate(
            Span[UInt8, o](
                unsafe_ptr=s.unsafe_ptr().unsafe_origin_cast[o](),
                length=s.byte_length(),
            )
        )

    @always_inline
    def iterate[
        o: ImmOrigin
    ](mut self, s: StringSpan[o]) -> OnDemandRef[
        o, origin_of(self._index.positions)
    ]:
        """Index a `StringSpan` in place for On-Demand access."""
        return self.iterate(s.as_bytes())

    @always_inline
    def document(self) -> ref[self._doc] Document:
        """Borrow the underlying `Document` from the most recent `parse()`."""
        return self._doc


# =============================================================================
# Public API (Python-compatible)
# =============================================================================


def parse_document(var s: String, max_depth: Int = 0) raises -> Document:
    """Parse JSON into an owned tape-backed `Document` without `ArcPointer`.

    Call `doc.root_ref()` for zero-refcount, zero-allocation DOM traversal
    via `ValueRef[origin_of(doc)]`.
    """
    return parse_two_pass_tape(s^, max_depth=max_depth)


def parse_document(
    bytes: Span[UInt8, _], max_depth: Int = 0
) raises -> Document:
    """Parse raw JSON bytes into an owned tape-backed `Document` in one
    fused SIMD pass without `ArcPointer`.

    Call `doc.root_ref()` for zero-refcount, zero-allocation DOM traversal.
    """
    return parse_bytes_to_document(bytes, max_depth=max_depth)


def loads[target: StaticString = "cpu"](var s: String) raises -> Value:
    """Deserialize JSON string to a Value (like Python's json.loads).

    The parsed document owns its input, so `s` is taken by value. Pass
    a string you no longer need with `^` and it is moved rather than
    copied.

    Parameters:
        target: Parsing target/backend. Options: "cpu" (default, pure Mojo),
            "cpu-simdjson" (FFI), or "gpu" (for large files).

    Args:
        s: JSON string to parse.

    Returns:
        Parsed Value.

    Example:
        var data = loads('{"name": "Alice"}')
        var data = loads[target="gpu"](large_json)  # GPU for large files.
        var data = loads[target="cpu-simdjson"](s)  # Use simdjson FFI.
    """

    return _loads_value[target](s^)


def _loads_value[
    target: StaticString
](var s: String, max_depth: Int = 0) raises -> Value:
    """The body of `loads`, callable without overload ambiguity.

    `loads` is overloaded on its parameters as well as its arguments,
    so a call with one explicit parameter inside this module can match
    the NDJSON form. Calls that mean "one value" come here instead.
    """
    comptime if target == "cpu":
        return parse_cpu_native_tape(s^, max_depth=max_depth)
    elif target == "cpu-simdjson":
        return _parse_cpu_simdjson(s)
    elif target == "gpu":
        # The GPU pipeline cannot be reached from here. Mojo resolves
        # every import statement it can see, whether or not the branch
        # holding it survives `comptime if`, so a `from .gpu import ...`
        # anywhere in this module would make `max-core` a hard
        # requirement of `import json`. Keeping the GPU entry point in
        # `json/gpu/backend.mojo`, which nothing on the CPU path imports,
        # is what lets the default install need only Mojo and simdjson.
        comptime assert (
            False
        ), "target='gpu' moved in 0.4.0: install max-core and call json_gpu"
    else:
        return parse_cpu_native_tape(s^, max_depth=max_depth)


def loads[target: StaticString = "cpu"](bytes: Span[UInt8, _]) raises -> Value:
    """Deserialize JSON bytes to a Value.

    The same parse as the string form, for callers that already hold
    bytes: a file buffer, a `List[UInt8]`, or a slice of a larger
    document. The bytes are copied once into the document that backs
    the returned `Value`, instead of being turned into a `String` by
    the caller and copied again on the way in.

    The bytes are checked for well-formed UTF-8 before anything else.
    They have to be: `String` carries that as an invariant, so handing
    it ill-formed bytes is undefined behaviour and trips an assertion
    under `-D ASSERT=all`. An ill-formed input raises here instead,
    which is the same outcome the parser would have reached for a
    string, reported earlier and by position.

    Parameters:
        target: Parsing target/backend. Options: "cpu" (default, pure Mojo),
            "cpu-simdjson" (FFI), or "gpu" (for large files).

    Args:
        bytes: JSON text to parse.

    Returns:
        Parsed Value.

    Example:
        var data = loads(buffer.as_bytes()).
    """
    comptime if target == "cpu":
        return parse_cpu_native_bytes(bytes)
    else:
        if not is_valid_utf8(bytes):
            raise Error("invalid UTF-8 in input")
        return _loads_value[target](String(unsafe_from_utf8=bytes))


def loads[
    target: StaticString = "cpu"
](bytes: Span[UInt8, _], config: ParserConfig) raises -> Value:
    """Deserialize JSON bytes with custom configuration.

    Validates UTF-8 once before constructing the document's owned buffer,
    then parses according to `config`. On the default `"cpu"` target without
    comments or trailing commas, `config.max_depth` is enforced directly
    during stage 2 with no extra copy or preprocessing pass.

    Parameters:
        target: "cpu" (default), "cpu-simdjson", or "gpu".

    Args:
        bytes: JSON text to parse.
        config: Parser configuration (`max_depth`, `allow_comments`,
            `allow_trailing_comma`, `ijson`).

    Returns:
        Parsed Value.
    """
    comptime if target == "cpu":
        if (
            not config.allow_comments
            and not config.allow_trailing_comma
            and not config.ijson
        ):
            return parse_cpu_native_bytes(bytes, max_depth=config.max_depth)
    if not is_valid_utf8(bytes):
        raise Error("invalid UTF-8 in input")
    return loads[target](String(unsafe_from_utf8=bytes), config)


def loads[
    target: StaticString = "cpu"
](var s: String, config: ParserConfig) raises -> Value:
    """Deserialize JSON with custom configuration.

    Parameters:
        target: "cpu" (default), "cpu-simdjson", or "gpu".

    Args:
        s: JSON string to parse.
        config: Parser configuration (allow_comments, allow_trailing_comma, max_depth).

    Returns:
        Parsed Value.

    Example:
        var data = loads('{"a": 1} // comment', ParserConfig(allow_comments=True)).
    """

    # The surrogate rule reads the source, because parsing turns an
    # unpaired escape into U+FFFD and that is indistinguishable from a
    # literal one. The uniqueness rule reads the parse, because it is
    # about structure. Both run only when asked for.
    if config.ijson:
        check_no_unpaired_surrogates(s)

    var value: Value
    comptime if target == "cpu":
        if not config.allow_comments and not config.allow_trailing_comma:
            value = parse_cpu_native_tape(s^, max_depth=config.max_depth)
        else:
            var preprocessed = preprocess_json(s, config)
            value = parse_cpu_native_tape(
                preprocessed^, max_depth=config.max_depth
            )
    else:
        var preprocessed = preprocess_json(s, config)
        value = _loads_value[target](preprocessed^)

    if config.ijson:
        check_unique_member_names(value)
    return value^


def loads[
    target: StaticString = "cpu",
    format: StaticString = "json",
](var s: String) raises -> List[Value]:
    """Deserialize NDJSON string to a list of Values.

    Parameters:
        target: "cpu" (default), "cpu-simdjson", or "gpu".
        format: Must be "ndjson" for this overload.

    Args:
        s: NDJSON string (one JSON value per line).

    Returns:
        List of parsed Values.

    Example:
        var values = loads[format="ndjson"]('{"a":1}\\n{"a":2}').
    """

    comptime if format != "ndjson":
        comptime assert False, "Use format='ndjson' for List[Value] return type"

    var result = List[Value]()
    var lines = _split_lines(s)

    for i in range(len(lines)):
        var line = lines[i]
        if _is_whitespace_only(line):
            continue
        var value = _loads_value[target](line)
        result.append(value^)

    return result^


def loads[lazy: Bool](s: String) raises -> LazyValue:
    """Create a lazy JSON value for on-demand parsing (CPU only).

    Parameters:
        lazy: Must be True (required, no default).

    Args:
        s: JSON string.

    Returns:
        LazyValue that parses on demand.

    Example:
        var lazy = loads[lazy=True](huge_json)
        var name = lazy.get("/users/0/name")  # Only parses this path.

    Note:
        Lazy parsing is CPU-only. For GPU, use `loads[target="gpu"]` directly.
    """

    comptime if not lazy:
        comptime assert False, "Use lazy=True for LazyValue return type"

    return LazyValue(s)


def load[target: StaticString = "cpu"](mut f: FileHandle) raises -> Value:
    """Deserialize JSON from file to a Value (like Python's json.load).

    Parameters:
        target: "cpu" (default), "cpu-simdjson", or "gpu".

    Args:
        f: FileHandle to read JSON from.

    Returns:
        Parsed Value.

    Example:
        with open("data.json", "r") as f:
            var data = load(f).
    """
    var content = f.read()
    return loads[target](content)


def load[
    target: StaticString = "cpu"
](mut f: FileHandle, config: ParserConfig) raises -> Value:
    """Deserialize JSON from file with custom configuration.

    Parameters:
        target: "cpu" (default), "cpu-simdjson", or "gpu".

    Args:
        f: FileHandle to read JSON from.
        config: Parser configuration.

    Returns:
        Parsed Value.
    """
    var content = f.read()
    return loads[target](content, config)


def load[target: StaticString = "cpu"](path: String) raises -> Value:
    """Load JSON/NDJSON from file path. Auto-detects format from extension.

    Parameters:
        target: "cpu" (default), "cpu-simdjson", or "gpu".

    Args:
        path: Path to .json or .ndjson file.

    Returns:
        Value (for .json) or Value array (for .ndjson).

    Example:
        var data = load("config.json")           # Returns object/value.
        var items = load("data.ndjson")          # Returns array of values.
        var big = load[target="gpu"]("large.json").
    """
    var f = open(path, "r")
    var content = f.read()
    f^.close()

    # Auto-detect NDJSON from extension
    if path.endswith(".ndjson"):
        var values = loads[target, format="ndjson"](content)
        return _list_to_array_value(values)

    return loads[target](content)


def _list_to_array_value(values: List[Value]) raises -> Value:
    """Convert `List[Value]` to a tape-backed array `Value`.

    Serializes each element to JSON and re-parses the joined `[ ... ]`
    payload through the canonical CPU pipeline so the result is a
    standard tape-backed view.
    """
    var count = len(values)
    if count == 0:
        return loads("[]")

    var raw = String("[")
    for i in range(count):
        if i > 0:
            raw += ","
        raw += dumps(values[i])
    raw += "]"
    return loads(raw)


def load[
    target: StaticString = "cpu",
    format: StaticString = "json",
](path: String) raises -> List[Value]:
    """Load NDJSON from file path -> `List[Value]` (matches `loads[format='ndjson']`).

    Parameters:
        target: "cpu" (default), "cpu-simdjson", or "gpu".
        format: Must be "ndjson" for this overload.

    Args:
        path: Path to a `.ndjson` file.

    Returns:
        List of parsed Values (one per non-empty line).

    Example:
        var events = load[format="ndjson"]("logs.ndjson")
        for event in events:
            print(event["msg"].string_value()).

    Note:
        This overload returns `List[Value]`, matching
        `loads[format='ndjson']`. The plain-extension auto-detection
        (`load("x.ndjson") -> Value`) still works for backward
        compatibility but wraps the records in an array Value; new
        code should prefer this typed overload.
    """

    comptime if format != "ndjson":
        comptime assert False, "Use format='ndjson' for List[Value] return type"

    var f = open(path, "r")
    var content = f.read()
    f^.close()
    return loads[target, format="ndjson"](content)


def load[streaming: Bool](path: String) raises -> StreamingParser:
    """Stream large files line by line (CPU only, for memory efficiency).

    Parameters:
        streaming: Must be True.

    Args:
        path: Path to NDJSON file.

    Returns:
        StreamingParser iterator.

    Example:
        var parser = load[streaming=True]("huge.ndjson")
        while parser.has_next():
            var item = parser.next()
        parser.close().

    Note:
        Streaming is CPU-only (for memory efficiency, not speed).
        For GPU speed on files that fit in memory, use `load[target="gpu"]("file.ndjson")`.
    """

    comptime if not streaming:
        comptime assert False, "Use streaming=True for StreamingParser"

    return StreamingParser(path)
