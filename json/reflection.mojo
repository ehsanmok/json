"""Reflection-based JSON serialization and deserialization.

Zero-boilerplate serde for Mojo structs using compile-time reflection.
Structs are automatically mapped to/from JSON objects by reflecting over
field names and types at compile time.

Supported field types:
    Scalars: Int, Int64, Bool, Float64, Float32, String
    Containers: List[Int], List[String], List[Float64], List[Bool],
                Optional[Int], Optional[String], Optional[Float64], Optional[Bool]
    Nested structs (recursive reflection)
    Value (raw JSON pass-through)

Serialization requires no traits -- any struct works:

    @fieldwise_init
    struct Point:
        var x: Int
        var y: Int

    var json = serialize_json(Point(1, 2))  # {"x":1,"y":2}

Deserialization requires Defaultable and Movable:

    @fieldwise_init
    struct Point(Defaultable, Movable):
        var x: Int
        var y: Int

        def __init__(out self):
            self.x = 0
            self.y = 0

    var p = deserialize_json[Point]('{"x":1,"y":2}')
"""

from std.builtin.rebind import downcast
from std.collections import Optional, List, Dict
from std.memory import MaybeUninit

from .unicode import unescape_json_string_span
from .reader import (
    JsonReader,
    KeySpan,
    write_validated_json,
    write_validated_string_array,
)
from .value import Value, Null
from .value.value import write_value
from .writer import JsonWriter
from .parser import loads
from .serialize import dumps
from .deserialize import get_string, get_int, get_bool, get_float

# ---------------------------------------------------------------------------
# Compile-time type name constants
# ---------------------------------------------------------------------------

comptime _INT_NAME = reflect[Int].name()
comptime _INT64_NAME = reflect[Int64].name()
comptime _INT32_NAME = reflect[Int32].name()
comptime _INT16_NAME = reflect[Int16].name()
comptime _INT8_NAME = reflect[Int8].name()
comptime _UINT64_NAME = reflect[UInt64].name()
comptime _UINT32_NAME = reflect[UInt32].name()
comptime _UINT16_NAME = reflect[UInt16].name()
comptime _UINT8_NAME = reflect[UInt8].name()
comptime _BOOL_NAME = reflect[Bool].name()
comptime _STRING_NAME = reflect[String].name()
comptime _VALUE_NAME = reflect[Value].name()

comptime _OPT_INT_NAME = reflect[Optional[Int]].name()
comptime _OPT_STRING_NAME = reflect[Optional[String]].name()
comptime _OPT_FLOAT64_NAME = reflect[Optional[Float64]].name()
comptime _OPT_BOOL_NAME = reflect[Optional[Bool]].name()

comptime _LIST_INT_NAME = reflect[List[Int]].name()
comptime _LIST_STRING_NAME = reflect[List[String]].name()
comptime _LIST_FLOAT64_NAME = reflect[List[Float64]].name()
comptime _LIST_BOOL_NAME = reflect[List[Bool]].name()

# Composite reflected types: Dict[String, T], nested Lists, Optional<->List combos.
comptime _DICT_STRING_INT_NAME = reflect[Dict[String, Int]].name()
comptime _DICT_STRING_STRING_NAME = reflect[Dict[String, String]].name()
comptime _DICT_STRING_FLOAT64_NAME = reflect[Dict[String, Float64]].name()
comptime _DICT_STRING_BOOL_NAME = reflect[Dict[String, Bool]].name()

comptime _LIST_OPT_INT_NAME = reflect[List[Optional[Int]]].name()
comptime _LIST_OPT_STRING_NAME = reflect[List[Optional[String]]].name()

comptime _OPT_LIST_INT_NAME = reflect[Optional[List[Int]]].name()
comptime _OPT_LIST_STRING_NAME = reflect[Optional[List[String]]].name()

comptime _LIST_LIST_INT_NAME = reflect[List[List[Int]]].name()
comptime _LIST_LIST_STRING_NAME = reflect[List[List[String]]].name()

comptime _Base = Deinitable & Movable
comptime _JsonStruct = Defaultable & Movable & Deinitable


# ===================================================================
# Generic container emission
# ===================================================================
#
# Dispatch is by type through a trait, not by the spelling of a type's
# name. The ladder this replaces matched `reflect[T].name()` against a
# constant per supported type, which meant a new constant and a new arm
# for every combination, and one of its comparisons was a substring
# test that made `List[Float64]` fail to compile.
#
# The obstacle a name ladder was working around is real: inside a
# function parametric on `T`, a reflected field type stays symbolic --
# bound only by `AnyType` -- so `E` cannot be deduced from `List[E]`,
# no `[E](List[E])` overload matches, and even `len()` does not
# resolve.
#
# Retroactive conformance solves it. Inside an extension body, the
# container's own element parameter is concrete for each
# instantiation, so an ordinary generic call deduces the element type
# by argument deduction, and `_ser_into` reaches it through
# `conforms_to` plus `downcast` without ever naming `E`. That is what
# makes `List[<struct>]`, `Optional[List[Int]]` and
# `Dict[String, <struct>]` work through one path.
#
# Ordering is the one subtlety: `List`, `Optional` and `Dict` are
# themselves structs, so the conformance check has to run before
# `reflect[T].is_struct()`, or a list would be serialized as an object
# holding its data pointer, length and capacity.


trait JsonWriteable:
    """Direct streaming JSON emission into a `JsonWriter`.

    Implement this on zero-copy view or projection structs that need to
    stream fields or computed arrays into a `JsonWriter` without
    allocating an intermediate `Value` tree or copying containers.
    """

    def write_json(self, mut w: JsonWriter) raises:
        ...


trait _JsonEmit:
    """Emit self as JSON into a writer. Internal."""

    def emit_json(self, mut w: JsonWriter) raises:
        ...


struct JsonStr[o: ImmOrigin](Copyable, JsonWriteable):
    """Zero-copy borrowed string view for reflection-based JSON emission."""

    var bytes: Span[UInt8, Self.o]

    @always_inline
    def __init__(out self, s: StringSpan[Self.o]):
        self.bytes = s.as_bytes()

    @always_inline
    def __init__(out self, bytes: Span[UInt8, Self.o]):
        self.bytes = bytes

    @always_inline
    def __init__(out self, ref[Self.o] s: String):
        var raw = s.as_bytes()
        self.bytes = Span[UInt8, Self.o](
            unsafe_ptr=raw.unsafe_ptr().unsafe_origin_cast[Self.o](),
            length=len(raw),
        )

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        w.write_string_span(self.bytes)


struct JsonSlice[T: AnyType, o: ImmOrigin](Copyable, JsonWriteable):
    """Zero-copy borrowed sequence view for reflection-based JSON emission."""

    var data: Span[Self.T, Self.o]

    @always_inline
    def __init__(out self, data: Span[Self.T, Self.o]):
        self.data = data

    @always_inline
    def __init__[
        mut: Bool, span_o: Origin[mut=mut], //
    ](
        out self: JsonSlice[Self.T, ImmOrigin(span_o)],
        data: Span[Self.T, span_o],
    ):
        self.data = Span[Self.T, ImmOrigin(span_o)](data)

    @always_inline
    def __init__[
        U: Copyable, //
    ](out self: JsonSlice[U, Self.o], ref[Self.o] items: List[U]):
        var raw = Span(items)
        self.data = Span[U, Self.o](
            unsafe_ptr=raw.unsafe_ptr().unsafe_origin_cast[Self.o](),
            length=len(raw),
        )

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        w.write_byte(UInt8(0x5B))
        var n = len(self.data)
        var ptr = self.data.unsafe_ptr()
        for i in range(n):
            if i > 0:
                w.write_byte(UInt8(0x2C))
            _ser_into(w, ptr.unsafe_offset(i)[])
        w.write_byte(UInt8(0x5D))


struct JsonRef[T: AnyType, o: ImmOrigin](Copyable, JsonWriteable):
    """Zero-copy borrowed reference view for nested structs or values."""

    var ptr: Pointer[Self.T, Self.o]

    @always_inline
    def __init__(out self, ref[Self.o] value: Self.T):
        self.ptr = Pointer(to=value)

    @always_inline
    def __init__(out self, ptr: Pointer[Self.T, Self.o]):
        self.ptr = ptr

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        _ser_into(w, self.ptr[])


trait JsonItemWriter:
    """Emits one borrowed element of type `Self.Item` into a `JsonWriter`."""

    comptime Item: AnyType

    def write_item(self, item: Self.Item, mut w: JsonWriter) raises:
        ...


struct JsonMappedSlice[W: JsonItemWriter & Copyable & Deinitable, o: ImmOrigin](
    Copyable, JsonWriteable
):
    """Zero-copy projected sequence view for reflection-based JSON emission.

    Streams `data` directly into `JsonWriter` as a JSON array by calling
    `writer.write_item(item, w)` on each element without intermediate
    allocations.
    """

    var data: Span[Self.W.Item, Self.o]
    var writer: Self.W

    @always_inline
    def __init__[
        U: AnyType, mut: Bool, span_o: Origin[mut=mut], //
    ](
        out self: JsonMappedSlice[Self.W, ImmOrigin(span_o)],
        data: Span[U, span_o],
        writer: Self.W,
    ):
        var imm = Span[U, ImmOrigin(span_o)](data)
        self.data = rebind[Span[Self.W.Item, ImmOrigin(span_o)]](imm)
        self.writer = writer.copy()

    @always_inline
    def __init__[
        U: Copyable, //
    ](out self, ref[Self.o] items: List[U], writer: Self.W,):
        var raw = Span(items)
        var imm = Span[U, Self.o](
            unsafe_ptr=raw.unsafe_ptr().unsafe_origin_cast[Self.o](),
            length=len(raw),
        )
        self.data = rebind[Span[Self.W.Item, Self.o]](imm)
        self.writer = writer.copy()

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        w.write_byte(UInt8(0x5B))
        var n = len(self.data)
        var ptr = self.data.unsafe_ptr()
        for i in range(n):
            if i > 0:
                w.write_byte(UInt8(0x2C))
            self.writer.write_item(ptr.unsafe_offset(i)[], w)
        w.write_byte(UInt8(0x5D))


trait JsonIndexWriter:
    """Emits the element at `index` (`0 ..< count`) into a `JsonWriter`."""

    def write_at(self, index: Int, mut w: JsonWriter) raises:
        ...


struct JsonIndexedArray[W: JsonIndexWriter & Copyable & Deinitable](
    Copyable, JsonWriteable
):
    """Zero-copy indexed array view for non-`Span` sources (e.g. DB rows).

    Streams `count` elements directly into `JsonWriter` as a JSON array by
    calling `writer.write_at(i, w)` for `i in range(count)`.
    """

    var count: Int
    var writer: Self.W

    @always_inline
    def __init__(out self, count: Int, writer: Self.W):
        self.count = count
        self.writer = writer.copy()

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        w.write_byte(UInt8(0x5B))
        for i in range(self.count):
            if i > 0:
                w.write_byte(UInt8(0x2C))
            self.writer.write_at(i, w)
        w.write_byte(UInt8(0x5D))


struct RawJson[o: ImmOrigin](Copyable, JsonWriteable):
    """Pre-formatted raw JSON bytes emitted verbatim into a `JsonWriter`."""

    var bytes: Span[UInt8, Self.o]

    @always_inline
    def __init__(out self, bytes: Span[UInt8, Self.o]):
        self.bytes = bytes

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        w.write_bytes(self.bytes)


struct ValidatedRawJson[o: ImmOrigin, strict_surrogates: Bool = False](
    Copyable, JsonWriteable
):
    """Raw JSON bytes validated (RFC 8259) and compacted into `JsonWriter`.

    Unlike `RawJson`, which emits bytes verbatim without checking them,
    this validates the input in place with zero heap allocations and
    strips insignificant whitespace before writing into `w`.
    """

    var bytes: Span[UInt8, Self.o]

    @always_inline
    def __init__(out self, bytes: Span[UInt8, Self.o]):
        self.bytes = bytes

    @always_inline
    def __init__(out self, s: StringSpan[Self.o]):
        self.bytes = s.as_bytes()

    @always_inline
    def __init__(out self, ref[Self.o] s: String):
        var raw = s.as_bytes()
        self.bytes = Span[UInt8, Self.o](
            unsafe_ptr=raw.unsafe_ptr().unsafe_origin_cast[Self.o](),
            length=len(raw),
        )

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        write_validated_json(
            w, self.bytes, strict_surrogates=Self.strict_surrogates
        )


struct ValidatedStringArray[o: ImmOrigin, strict_surrogates: Bool = False](
    Copyable, JsonWriteable
):
    """Raw JSON string array validated (RFC 8259) and compacted into `JsonWriter`.

    Zero-allocation reflection view for pre-encoded JSON string arrays
    (for example a database `json`/`jsonb` array column). Rejects
    non-string elements, malformed escapes, invalid UTF-8, trailing
    commas, trailing data, and (when `strict_surrogates=True`) unpaired
    UTF-16 surrogate escapes.
    """

    var bytes: Span[UInt8, Self.o]

    @always_inline
    def __init__(out self, bytes: Span[UInt8, Self.o]):
        self.bytes = bytes

    @always_inline
    def __init__(out self, s: StringSpan[Self.o]):
        self.bytes = s.as_bytes()

    @always_inline
    def __init__(out self, ref[Self.o] s: String):
        var raw = s.as_bytes()
        self.bytes = Span[UInt8, Self.o](
            unsafe_ptr=raw.unsafe_ptr().unsafe_origin_cast[Self.o](),
            length=len(raw),
        )

    @always_inline
    def write_json(self, mut w: JsonWriter) raises:
        write_validated_string_array(
            w, self.bytes, strict_surrogates=Self.strict_surrogates
        )


__extension String(_JsonEmit):
    @always_inline
    def emit_json(self, mut w: JsonWriter) raises:
        w.write_string_span(self.as_bytes())


__extension Bool(_JsonEmit):
    @always_inline
    def emit_json(self, mut w: JsonWriter) raises:
        w.write_bool(self)


__extension SIMD(_JsonEmit):
    def emit_json(self, mut w: JsonWriter) raises:
        """Every numeric width through one arm.

        A `Float64` field reflects under its canonical SIMD spelling,
        as do `Int32`, `UInt8` and the rest, so matching them by name
        meant a constant per width and a ladder to walk. The element
        type is a parameter here, so one branch on what it is covers
        all of them, and a wider vector -- which JSON has no scalar
        spelling for -- becomes an array of its lanes.
        """
        comptime if Self.length == 1:
            comptime if Self.dtype.is_floating_point():
                w.write_float(Float64(self[0]))
            elif Self.dtype.is_signed():
                w.write_int(Int64(self[0]))
            else:
                w.write_uint(UInt64(self[0]))
        else:
            w.write_byte(UInt8(0x5B))
            comptime for lane in range(Self.length):
                comptime if lane > 0:
                    w.write_byte(UInt8(0x2C))
                comptime if Self.dtype.is_floating_point():
                    w.write_float(Float64(self[lane]))
                elif Self.dtype.is_signed():
                    w.write_int(Int64(self[lane]))
                else:
                    w.write_uint(UInt64(self[lane]))
            w.write_byte(UInt8(0x5D))


trait _JsonEstimate:
    """Fast serialized-size estimate for container types. Internal."""

    def estimate_json_size(self) -> Int:
        ...


__extension List(_JsonEmit):
    @always_inline
    def emit_json(self, mut w: JsonWriter) raises:
        var n = len(self)
        if n == 0:
            w.write_comptime_bytes["[]"]()
            return
        comptime elem_budget = _comptime_scalar_max_bytes[Self.T]()
        comptime if elem_budget > 0:
            w.ensure(2 + n * (elem_budget + 1))
            w._write_byte_unchecked(UInt8(0x5B))
            _ser_scalar_unchecked[Self.T](w, self[0])
            for i in range(1, n):
                w._write_byte_unchecked(UInt8(0x2C))
                _ser_scalar_unchecked[Self.T](w, self[i])
            w._write_byte_unchecked(UInt8(0x5D))
        else:
            w.write_byte(UInt8(0x5B))
            _ser_into(w, self[0])
            for i in range(1, n):
                w.write_byte(UInt8(0x2C))
                _ser_into(w, self[i])
            w.write_byte(UInt8(0x5D))


__extension List(_JsonEstimate):
    @always_inline
    def estimate_json_size(self) -> Int:
        var n = len(self)
        if n == 0:
            return 2
        var per = _estimate_size(self[0]) + 1
        return 2 + n * per


__extension Optional(_JsonEmit):
    @always_inline
    def emit_json(self, mut w: JsonWriter) raises:
        if self:
            _ser_into(w, self.value())
        else:
            w.write_null()


__extension Optional(_JsonEstimate):
    @always_inline
    def estimate_json_size(self) -> Int:
        if self:
            return _estimate_size(self.value())
        return 4


__extension Dict(_JsonEmit):
    def emit_json(self, mut w: JsonWriter) raises:
        w.write_byte(UInt8(0x7B))
        var first = True
        for entry in self.items():
            if not first:
                w.write_byte(UInt8(0x2C))
            first = False
            comptime if Self.K == String:
                w.write_string_span(rebind[String](entry.key).as_bytes())
            else:
                comptime assert False, (
                    "a JSON object's keys are strings; Dict[K, V] needs K ="
                    " String"
                )
            w.write_byte(UInt8(0x3A))
            _ser_into(w, entry.value)
        w.write_byte(UInt8(0x7D))


__extension Dict(_JsonEstimate):
    @always_inline
    def estimate_json_size(self) -> Int:
        return 2 + len(self) * 24


__extension Value(_JsonEmit):
    def emit_json(self, mut w: JsonWriter) raises:
        write_value(w, self)


__extension Value(_JsonEstimate):
    @always_inline
    def estimate_json_size(self) -> Int:
        return 32


# ===================================================================
# Borrowed zero-copy string for deserialization
# ===================================================================


struct BorrowedStr[o: ImmOrigin](
    Copyable,
    Defaultable,
    Equatable,
    Movable,
    Writable,
    _JsonEmit,
    _JsonEstimate,
    _JsonParse,
):
    """Zero-copy string view for reflected deserialization.

    When decoded with `deserialize_json_borrowed[T](bytes)` from a clean
    JSON string (no backslash escapes), this holds a direct `Span[UInt8, o]`
    slice into the input buffer with zero heap allocation. Only when the JSON
    string contains escapes (or when decoded through an owning path whose
    origin does not match `Self.o`) does it materialize an owned `String`.
    """

    var _span: Span[UInt8, Self.o]
    var _owned: String
    var _is_owned: Bool

    def __init__(out self):
        self._span = Span[UInt8, Self.o]()
        self._owned = String()
        self._is_owned = True

    def __init__(out self, span: Span[UInt8, Self.o]):
        self._span = span
        self._owned = String()
        self._is_owned = False

    def __init__(out self, var owned: String):
        self._span = Span[UInt8, Self.o]()
        self._owned = owned^
        self._is_owned = True

    @always_inline
    def is_borrowed(self) -> Bool:
        """True if backed zero-copy by the input buffer (no heap allocation)."""
        return not self._is_owned

    @always_inline
    def as_bytes(self) -> Span[UInt8, origin_of(self)]:
        if self._is_owned:
            return rebind[Span[UInt8, origin_of(self)]](self._owned.as_bytes())
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=self._span.unsafe_ptr().unsafe_origin_cast[
                origin_of(self)
            ](),
            length=len(self._span),
        )

    @always_inline
    def as_span(self) -> StringSpan[origin_of(self)]:
        return StringSpan[origin_of(self)](unsafe_from_utf8=self.as_bytes())

    @always_inline
    def byte_length(self) -> Int:
        if self._is_owned:
            return self._owned.byte_length()
        return len(self._span)

    def to_string(self) -> String:
        if self._is_owned:
            return self._owned.copy()
        return String(unsafe_from_utf8=self._span)

    def write_to[W: Writer](self, mut writer: W):
        writer.write(self.as_span())

    def __eq__(self, other: Self) -> Bool:
        return self.as_span() == other.as_span()

    def __eq__(self, other: String) -> Bool:
        return self.as_span() == StringSpan(other)

    def __eq__(self, other: StringLiteral) -> Bool:
        return self.as_span() == StringSpan(other)

    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def __ne__(self, other: String) -> Bool:
        return not (self == other)

    @always_inline
    def emit_json(self, mut w: JsonWriter) raises:
        w.write_string_span(self.as_bytes())

    @always_inline
    def estimate_json_size(self) -> Int:
        return self.byte_length() + 4

    @staticmethod
    @always_inline
    def read_into[
        ro: ImmOrigin, po: MutOrigin
    ](mut r: JsonReader[ro], ptr: Pointer[Self, po]) raises:
        var bounds = r.read_string_bounds()
        var start = bounds[0]
        var end = bounds[1]
        var escaped = bounds[2]
        if not escaped:
            comptime if Span[UInt8, ro] == Span[UInt8, Self.o]:
                var borrowed = Span[UInt8, Self.o](
                    unsafe_ptr=r.data.unsafe_ptr()
                    .unsafe_offset(start)
                    .unsafe_origin_cast[Self.o](),
                    length=end - start,
                )
                ptr.unsafe_write(Self(borrowed))
                return
            ptr.unsafe_write(Self(String(unsafe_from_utf8=r.data[start:end])))
            return
        var expanded = unescape_json_string_span(r.data, start, end)
        ptr.unsafe_write(Self(String(unsafe_from_utf8=expanded)))


# ===================================================================
# Generic container reading
# ===================================================================
#
# The mirror of `_JsonEmit`, and the same reason for existing: a
# container's element type is concrete inside its own extension body,
# so one `read_into` per container covers every element type instead
# of one arm per combination.
#
# These fill through a pointer rather than returning `Self`. Returning
# would require proving `Optional[T]` movable from inside an extension
# where `T` is only `AnyType`, which the compiler cannot do; filling a
# pointer only ever needs the concrete element type, which it can.
# Filling in place also means a decoded value is constructed once, at
# its final address, instead of being moved out of a temporary.


trait _JsonParse:
    """Read self from a reader, into a caller-provided slot. Internal."""

    @staticmethod
    def read_into[
        o: ImmOrigin, po: MutOrigin
    ](mut r: JsonReader[o], ptr: Pointer[Self, po]) raises:
        ...


__extension List(_JsonParse):
    @staticmethod
    def read_into[
        o: ImmOrigin, po: MutOrigin
    ](mut r: JsonReader[o], ptr: Pointer[Self, po]) raises:
        comptime E = downcast[Self.T, _Base]
        r.expect_array_begin()

        # Fast specialized inner loops for common homogeneous scalar/string
        # lists: avoids per-element MaybeUninit + try/except framing while
        # preserving exact element-indexed error reporting.
        comptime if E == Float64:
            var out = List[Float64]()
            var index = 0
            if r.next_element(True):
                out.reserve(8)
                while True:
                    try:
                        out.append(r.read_float[DType.float64]())
                    except e:
                        raise Error(
                            "element " + String(index) + ": " + String(e)
                        )
                    index += 1
                    if not r.next_element(False):
                        break
            ptr.unsafe_bitcast[List[Float64]]().unsafe_write(out^)
            return
        elif E == Int:
            var out = List[Int]()
            var index = 0
            if r.next_element(True):
                out.reserve(8)
                while True:
                    try:
                        out.append(Int(r.read_int[DType.int64]()))
                    except e:
                        raise Error(
                            "element " + String(index) + ": " + String(e)
                        )
                    index += 1
                    if not r.next_element(False):
                        break
            ptr.unsafe_bitcast[List[Int]]().unsafe_write(out^)
            return
        elif E == Int64:
            var out = List[Int64]()
            var index = 0
            if r.next_element(True):
                out.reserve(8)
                while True:
                    try:
                        out.append(r.read_int[DType.int64]())
                    except e:
                        raise Error(
                            "element " + String(index) + ": " + String(e)
                        )
                    index += 1
                    if not r.next_element(False):
                        break
            ptr.unsafe_bitcast[List[Int64]]().unsafe_write(out^)
            return
        elif E == String:
            var out = List[String]()
            var index = 0
            if r.next_element(True):
                out.reserve(8)
                while True:
                    try:
                        out.append(r.read_string())
                    except e:
                        raise Error(
                            "element " + String(index) + ": " + String(e)
                        )
                    index += 1
                    if not r.next_element(False):
                        break
            ptr.unsafe_bitcast[List[String]]().unsafe_write(out^)
            return

        var out = List[E]()
        var first = True
        var index = 0
        while r.next_element(first):
            if first:
                # JSON does not say how long an array is until it ends,
                # so the length has to be guessed or paid for. Growing
                # from nothing costs four allocations to reach eight
                # elements and six to reach thirty-two, which measured
                # four times the cost of one correctly sized
                # allocation. Eight covers the common small array in
                # one go and wastes at most seven slots; past that,
                # `append` doubles as before.
                out.reserve(8)
                first = False
            var slot = MaybeUninit[E]()
            try:
                _parse_into[E](r, Pointer(to=slot.unsafe_assume_init()))
            except e:
                slot^.unsafe_forget()
                raise Error("element " + String(index) + ": " + String(e))
            out.append(slot^.unsafe_assume_init())
            index += 1
        ptr.unsafe_bitcast[List[E]]().unsafe_write(out^)


__extension Optional(_JsonParse):
    @staticmethod
    def read_into[
        o: ImmOrigin, po: MutOrigin
    ](mut r: JsonReader[o], ptr: Pointer[Self, po]) raises:
        comptime E = downcast[Self.T, _Base]
        if r.try_null():
            ptr.unsafe_bitcast[Optional[E]]().unsafe_write(Optional[E](None))
            return
        var slot = MaybeUninit[E]()
        try:
            _parse_into[E](r, Pointer(to=slot.unsafe_assume_init()))
        except e:
            slot^.unsafe_forget()
            raise e
        var element = slot^.unsafe_assume_init()
        ptr.unsafe_bitcast[Optional[E]]().unsafe_write(Optional[E](element^))


trait _JsonOptional:
    """Marker: a field of this type may be absent from the document.

    Needed because "is this type an `Optional`" cannot be asked
    directly: testing `T == Optional[E]` requires already knowing `E`.
    A marker conformance answers it for every element type at once.
    """

    @staticmethod
    def json_absent[po: MutOrigin](ptr: Pointer[Self, po]):
        ...


__extension Optional(_JsonOptional):
    @staticmethod
    def json_absent[po: MutOrigin](ptr: Pointer[Self, po]):
        comptime E = downcast[Self.T, _Base]
        ptr.unsafe_bitcast[Optional[E]]().unsafe_write(Optional[E](None))


__extension Dict(_JsonParse):
    @staticmethod
    def read_into[
        o: ImmOrigin, po: MutOrigin
    ](mut r: JsonReader[o], ptr: Pointer[Self, po]) raises:
        comptime V = downcast[Self.V, _Base]
        comptime if Self.K == String:
            var out = Dict[String, V]()
            r.expect_object_begin()
            var first = True
            while r.next_member(first):
                first = False
                var key = r.read_key()
                var name = r.key_text(key)
                var slot = MaybeUninit[V]()
                try:
                    _parse_into[V](r, Pointer(to=slot.unsafe_assume_init()))
                except e:
                    slot^.unsafe_forget()
                    raise Error("key '" + name + "': " + String(e))
                out[name] = slot^.unsafe_assume_init()
            ptr.unsafe_bitcast[Dict[String, V]]().unsafe_write(out^)
        else:
            comptime assert (
                False
            ), "a JSON object's keys are strings; Dict[K, V] needs K = String"


__extension Value(_JsonParse):
    @staticmethod
    def read_into[
        o: ImmOrigin, po: MutOrigin
    ](mut r: JsonReader[o], ptr: Pointer[Self, po]) raises:
        """A raw passthrough field keeps the subtree as a document."""
        var span = r.skip_value()
        ptr.unsafe_bitcast[Value]().unsafe_write(
            loads(r.data[span[0] : span[1]])
        )


# ===================================================================
# Custom serde traits
# ===================================================================


trait JsonSerializable:
    """Override reflection serialization for a struct.

    Implement this to control exactly how a struct is serialized to a
    json Value. The reflection serializer will call ``to_json_value``
    instead of walking fields.

    Example::

        @fieldwise_init
        struct Color(JsonSerializable, Defaultable, Movable):
            var r: Int
            var g: Int
            var b: Int

            def to_json_value(self) raises -> Value:
                return loads(
                    '"rgb(' + String(self.r) + ","
                    + String(self.g) + "," + String(self.b) + ')"'
                )
    """

    def to_json_value(self) raises -> Value:
        ...


trait JsonDeserializable:
    """Override reflection deserialization for a struct.

    Implement this to control exactly how a struct is deserialized from
    a json Value. The reflection deserializer will call
    ``from_json_value`` instead of walking fields.

    Example::

        @fieldwise_init
        struct Color(JsonDeserializable, Defaultable, Movable):
            var r: Int
            var g: Int
            var b: Int

            @staticmethod
            def from_json_value(json: Value) raises -> Self:
                var s = json.string_value()
                # parse "rgb(r,g,b)" ...
                return Self(r=..., g=..., b=...)
    """

    @staticmethod
    def from_json_value(json: Value) raises -> Self:
        ...


# ===================================================================
# Public API -- Serialization
# ===================================================================


def serialize_json[T: AnyType, pretty: Bool = False](value: T) raises -> String:
    """Serialize any value to JSON through compile-time reflection.

    Indentation is a second pass over the compact output, on purpose:
    making it a mode of the first pass turns every separator in the
    comptime-unrolled emitter into a runtime branch and costs the
    compact path, which is the one that runs in anger.

    Parameters:
        T: The type, inferred from the argument.
        pretty: Indent with two spaces per level.

    Args:
        value: The value to serialize.

    Returns:
        The JSON text.

    Raises:
        If a custom `to_json_value` raises.
    """
    var est = _estimate_size[T](value)
    var cap = est + (est >> 2) + 64
    if cap < 256:
        cap = 256
    var w = JsonWriter(capacity=cap)
    _ser_into[T](w, value)
    comptime if pretty:
        return dumps(loads(w^.finish_string()), indent="  ")
    return w^.finish_string()


@always_inline
def serialize_json_into[T: AnyType](mut w: JsonWriter, value: T) raises:
    """Serialize into a writer the caller owns.

    For a caller emitting many values: the buffer is the expensive
    part, and `reset` makes it reusable. Also the way to splice a
    typed value into a larger document without it becoming its own
    `String` first.

    Parameters:
        T: The type, inferred from the argument.

    Args:
        w: The writer to emit into.
        value: The value to serialize.

    Raises:
        If a custom `to_json_value` raises.
    """
    _ser_into[T](w, value)


def serialize_value[T: AnyType](value: T) raises -> Value:
    """Serialize a struct to a json Value via compile-time reflection.

    Parameters:
        T: The struct type (inferred).

    Args:
        value: The struct instance.

    Returns:
        A json Value representing the JSON.
    """
    return loads(serialize_json[T](value))


# ===================================================================
# Public API -- Deserialization
# ===================================================================


def deserialize_json[T: _Base](json_str: String) raises -> T:
    """Read JSON into a struct through compile-time reflection.

    Reads straight from the bytes into the fields. The old path parsed
    into a tape-backed `Document`, wrapped it in `Value`, then walked
    that -- so decoding cost a whole document representation that was
    discarded one field later, an atomic refcount touch per access,
    and a `String` allocation per object key merely to compare it. It
    also could not build a list of structs at all.

    `T` needs only to be movable. It used to need a default
    constructor as well, because fields were overwritten in a
    default-built instance; they are now written once, into their
    final addresses.

    Parameters:
        T: The struct type to build.

    Args:
        json_str: The JSON text.

    Returns:
        The decoded value.

    Raises:
        If the text is not valid JSON, a required field is missing, or
        a field's value does not match its type. The message names the
        path to the offending field.
    """
    return deserialize_json[T](json_str.as_bytes())


def deserialize_json[T: _Base](json_bytes: Span[UInt8, _]) raises -> T:
    """Read JSON bytes into a struct through compile-time reflection.

    Parameters:
        T: The struct type to build.

    Args:
        json_bytes: The JSON text, as bytes.

    Returns:
        The decoded value.

    Raises:
        If the text is not valid JSON or does not match `T`.
    """
    var reader = JsonReader(json_bytes)
    var slot = MaybeUninit[T]()
    try:
        _parse_into[T](reader, Pointer(to=slot.unsafe_assume_init()))
    except e:
        slot^.unsafe_forget()
        raise e
    try:
        reader.expect_end()
    except e:
        # `_parse_into` above succeeded, so `slot` now holds a live `T`
        # (unlike the `except` above, where nothing was ever written) --
        # run its destructor rather than leaking it.
        slot^.unsafe_deinit()
        raise e
    return slot^.unsafe_assume_init()


def deserialize_json_borrowed[
    T: _Base, o: ImmOrigin
](json_bytes: Span[UInt8, o]) raises -> T:
    """Read JSON bytes into a struct whose `BorrowedStr[o]` fields borrow
    clean strings zero-copy directly from `json_bytes`.

    Escaped strings transparently fall back to owning an unescaped `String`.

    Parameters:
        T: The struct type to build (may contain `BorrowedStr[o]` fields).
        o: Origin of the backing input buffer, inferred from `json_bytes`.

    Args:
        json_bytes: The JSON text as bytes. Must outlive the returned `T`.

    Returns:
        The decoded value.

    Raises:
        If the text is not valid JSON or does not match `T`.
    """
    return deserialize_json[T](json_bytes)


def deserialize_value[T: _Base](json: Value) raises -> T:
    """Read a `Value` into a struct.

    Goes through the value's text, because the reader works on bytes
    and a `Value` is a position in a document rather than one. A
    caller with the text should hand over the text.

    Parameters:
        T: The struct type to build.

    Args:
        json: The value to read.

    Returns:
        The decoded value.

    Raises:
        If the value does not match `T`.
    """
    return deserialize_json[T](dumps(json))


def try_deserialize_json[T: _Base](json_str: String) -> Optional[T]:
    """`deserialize_json` without the raise.

    Parameters:
        T: The struct type to build.

    Args:
        json_str: The JSON text.

    Returns:
        The decoded value, or `None` if anything went wrong.
    """
    try:
        return deserialize_json[T](json_str)
    except:
        return None


# ===================================================================
# Internal -- serialization helpers
# ===================================================================


@always_inline
def _ser_into[T: AnyType](mut w: JsonWriter, value: T) raises:
    """Emit `value` as JSON into `w`.

    Dispatch is by type, not by the spelling of a type's name. The
    ladder this replaces matched `reflect[T].name()` against a
    constant per supported type, which meant every new combination
    needed a new constant and a new arm, `Optional` and `Dict` fields
    fell through to a path that built a `String` and copied it back
    in, and one of the comparisons was a substring test that made
    `List[Float64]` unusable.

    The scalar arms up front are not redundant with the `_JsonEmit`
    conformance below, which also covers them. Reaching a scalar
    through the trait costs an indirect call, and a record is mostly
    scalars -- routing them through it made the benchmark's document
    shape 45% slower. These arms compare types, not type names, so
    the substring test that used to make `List[Float64]` fail cannot
    come back.

    Order matters after that. A custom `to_json_value` wins over the
    default, so a type can override its own representation. And
    `_JsonEmit` has to come before `reflect[T].is_struct()`, because
    `List`, `Optional` and `Dict` are themselves structs and would
    otherwise be serialized field by field -- which is how a list once
    emitted its data pointer, length and capacity as a JSON object.
    """
    comptime if T == String:
        w.write_string(rebind[String](value))
    elif T == StaticString:
        w.write_string_span(rebind[StaticString](value).as_bytes())
    elif T == Int:
        w.write_int(Int64(rebind[Int](value)))
    elif T == Bool:
        w.write_bool(rebind[Bool](value))
    elif T == Float64:
        w.write_float(rebind[Float64](value))
    elif T == Int64:
        w.write_int(rebind[Int64](value))
    elif T == Int32:
        w.write_int(Int64(rebind[Int32](value)))
    elif T == UInt64:
        w.write_uint(rebind[UInt64](value))
    elif T == UInt:
        w.write_uint(UInt64(rebind[UInt](value)))
    elif T == Float32:
        w.write_float(Float64(rebind[Float32](value)))
    elif T == Int16:
        w.write_int(Int64(rebind[Int16](value)))
    elif T == Int8:
        w.write_int(Int64(rebind[Int8](value)))
    elif T == UInt32:
        w.write_uint(UInt64(rebind[UInt32](value)))
    elif T == UInt16:
        w.write_uint(UInt64(rebind[UInt16](value)))
    elif T == UInt8:
        w.write_uint(UInt64(rebind[UInt8](value)))
    elif conforms_to(T, JsonWriteable):
        rebind[downcast[T, JsonWriteable]](value).write_json(w)
    elif conforms_to(T, JsonSerializable):
        ref custom = rebind[downcast[T, JsonSerializable]](value)
        write_value(w, custom.to_json_value())
    elif conforms_to(T, _JsonEmit):
        rebind[downcast[T, _JsonEmit]](value).emit_json(w)
    elif reflect[T].is_struct():
        _ser_struct_into[T](w, value)
    else:
        comptime assert False, (
            "serialize_json: unsupported field type " + reflect[T].name()
        )


@always_inline
def _comptime_scalar_max_bytes[T: AnyType]() -> Int:
    """Maximum encoded JSON bytes for fixed-width scalar types, or 0 for
    variable-length / container / struct types."""
    comptime if T == Bool:
        return 5
    elif T == Int8 or T == UInt8:
        return 4
    elif T == Int16 or T == UInt16:
        return 6
    elif T == Int32 or T == UInt32:
        return 11
    elif T == Int or T == Int64 or T == UInt or T == UInt64:
        return 21
    elif T == Float32 or T == Float64:
        return 40
    else:
        return 0


@always_inline
def _ser_scalar_unchecked[T: AnyType](mut w: JsonWriter, value: T):
    """Emit a fixed-width scalar without capacity check.

    Caller MUST have ensured at least `_comptime_scalar_max_bytes[T]()` bytes.
    """
    comptime if T == Int:
        w._write_int_unchecked(Int64(rebind[Int](value)))
    elif T == Bool:
        w._write_bool_unchecked(rebind[Bool](value))
    elif T == Float64:
        w._write_float_unchecked(rebind[Float64](value))
    elif T == Int64:
        w._write_int_unchecked(rebind[Int64](value))
    elif T == Int32:
        w._write_int_unchecked(Int64(rebind[Int32](value)))
    elif T == UInt64:
        w._write_uint_unchecked(rebind[UInt64](value))
    elif T == UInt:
        w._write_uint_unchecked(UInt64(rebind[UInt](value)))
    elif T == Float32:
        w._write_float_unchecked(Float64(rebind[Float32](value)))
    elif T == Int16:
        w._write_int_unchecked(Int64(rebind[Int16](value)))
    elif T == Int8:
        w._write_int_unchecked(Int64(rebind[Int8](value)))
    elif T == UInt32:
        w._write_uint_unchecked(UInt64(rebind[UInt32](value)))
    elif T == UInt16:
        w._write_uint_unchecked(UInt64(rebind[UInt16](value)))
    elif T == UInt8:
        w._write_uint_unchecked(UInt64(rebind[UInt8](value)))


def _struct_run_budget[T: AnyType, start: Int]() -> Int:
    """Compile-time byte budget for the contiguous fixed-size run starting
    at field `start` up through the next variable-length field's key prefix
    (or the closing `}` if all remaining fields are fixed scalars)."""
    comptime field_count = reflect[T].field_count()
    comptime field_names = reflect[T].field_names()
    comptime field_types = reflect[T].field_types()
    var total = 0
    comptime for idx in range(start, field_count):
        comptime prefix_len = field_names[idx].byte_length() + 4
        total += prefix_len
        comptime scalar_max = _comptime_scalar_max_bytes[field_types[idx]]()
        comptime if scalar_max > 0:
            total += scalar_max
        else:
            return total
    return total + 1


@always_inline
def _estimate_size[T: AnyType](value: T) -> Int:
    """Fast O(1)/shallow estimate of the encoded JSON byte length of `value`."""
    comptime if T == String:
        return rebind[String](value).byte_length() + 4
    elif T == StaticString:
        return rebind[StaticString](value).byte_length() + 4
    elif T == Bool:
        return 5
    elif T == Float64 or T == Float32:
        return 14
    elif (
        T == Int
        or T == Int64
        or T == Int32
        or T == Int16
        or T == Int8
        or T == UInt
        or T == UInt64
        or T == UInt32
        or T == UInt16
        or T == UInt8
    ):
        return 8
    elif conforms_to(T, _JsonEstimate):
        return rebind[downcast[T, _JsonEstimate]](value).estimate_json_size()
    elif (
        conforms_to(T, JsonWriteable)
        or conforms_to(T, JsonSerializable)
        or conforms_to(T, _JsonEmit)
    ):
        return 32
    elif reflect[T].is_struct():
        comptime field_count = reflect[T].field_count()
        comptime field_names = reflect[T].field_names()
        comptime field_types = reflect[T].field_types()
        var total = 2
        comptime for idx in range(field_count):
            comptime prefix_len = field_names[idx].byte_length() + 4
            total += prefix_len
            ref field = reflect[T].field_ref[idx](value)
            total += _estimate_size[field_types[idx]](
                rebind[field_types[idx]](field)
            )
        return total
    else:
        return 32


@always_inline
def _ser_struct_into[T: AnyType](mut w: JsonWriter, value: T) raises:
    """Emit a struct as an object, unrolled at compile time.

    The field count and names are comptime, so each field's complete
    framing prefix (`{"<name>":` for field 0, `,"<name>":` for the
    rest) is baked at compile time and emitted with unrolled word
    stores. Contiguous runs of prefixes + fixed-width scalar fields
    share a single batched `w.ensure(...)` call and write unchecked.
    """
    comptime field_count = reflect[T].field_count()
    comptime field_names = reflect[T].field_names()
    comptime field_types = reflect[T].field_types()

    comptime if field_count == 0:
        w.write_comptime_bytes["{}"]()
    else:
        comptime for idx in range(field_count):
            comptime starts_run = (
                True if idx
                == 0 else _comptime_scalar_max_bytes[field_types[idx - 1]]()
                == 0
            )
            comptime if starts_run:
                comptime budget = _struct_run_budget[T, idx]()
                w.ensure(budget)
            comptime field_name = field_names[idx]
            comptime field_type = field_types[idx]
            comptime prefix = (('{"' if idx == 0 else ',"') + field_name + '":')
            w._write_comptime_bytes_unchecked[prefix]()
            ref field = reflect[T].field_ref[idx](value)
            comptime if _comptime_scalar_max_bytes[field_type]() > 0:
                _ser_scalar_unchecked[field_type](w, rebind[field_type](field))
            else:
                _ser_into[field_type](w, rebind[field_type](field))
        comptime last_is_scalar = (
            _comptime_scalar_max_bytes[field_types[field_count - 1]]() > 0
        )
        comptime if last_is_scalar:
            w._write_byte_unchecked(UInt8(0x7D))
        else:
            w.write_byte(UInt8(0x7D))


# ===================================================================
# Internal -- typed reading
# ===================================================================


@always_inline
def _parse_into[
    T: AnyType, o: ImmOrigin, po: MutOrigin
](mut r: JsonReader[o], ptr: Pointer[T, po]) raises:
    """Read one value of type `T` into the slot at `ptr`.

    The mirror of `_ser_into`, with the same ordering rules: scalars
    take a direct arm because reaching them through a trait costs an
    indirect call and a record is mostly scalars; a custom
    `from_json_value` wins over the default; and containers are
    checked before `reflect[T].is_struct()`, because `List`,
    `Optional` and `Dict` are themselves structs.
    """
    comptime if T == String:
        ptr.unsafe_bitcast[String]().unsafe_write(r.read_string())
    elif T == Int:
        ptr.unsafe_bitcast[Int]().unsafe_write(Int(r.read_int[DType.int64]()))
    elif T == Bool:
        ptr.unsafe_bitcast[Bool]().unsafe_write(r.read_bool())
    elif T == Float64:
        ptr.unsafe_bitcast[Float64]().unsafe_write(
            r.read_float[DType.float64]()
        )
    elif T == Int64:
        ptr.unsafe_bitcast[Int64]().unsafe_write(r.read_int[DType.int64]())
    elif T == Int32:
        ptr.unsafe_bitcast[Int32]().unsafe_write(r.read_int[DType.int32]())
    elif T == UInt64:
        ptr.unsafe_bitcast[UInt64]().unsafe_write(r.read_int[DType.uint64]())
    elif T == UInt:
        ptr.unsafe_bitcast[UInt]().unsafe_write(
            UInt(r.read_int[DType.uint64]())
        )
    elif T == Float32:
        ptr.unsafe_bitcast[Float32]().unsafe_write(
            r.read_float[DType.float32]()
        )
    elif T == Int16:
        ptr.unsafe_bitcast[Int16]().unsafe_write(r.read_int[DType.int16]())
    elif T == Int8:
        ptr.unsafe_bitcast[Int8]().unsafe_write(r.read_int[DType.int8]())
    elif T == UInt32:
        ptr.unsafe_bitcast[UInt32]().unsafe_write(r.read_int[DType.uint32]())
    elif T == UInt16:
        ptr.unsafe_bitcast[UInt16]().unsafe_write(r.read_int[DType.uint16]())
    elif T == UInt8:
        ptr.unsafe_bitcast[UInt8]().unsafe_write(r.read_int[DType.uint8]())
    elif conforms_to(T, JsonDeserializable):
        comptime C = downcast[T, JsonDeserializable & _Base]
        var span = r.skip_value()
        ptr.unsafe_bitcast[C]().unsafe_write(
            C.from_json_value(loads(r.data[span[0] : span[1]]))
        )
    elif conforms_to(T, _JsonParse):
        comptime P = downcast[T, _JsonParse]
        P.read_into(r, ptr.unsafe_bitcast[P]())
    elif reflect[T].is_struct():
        _parse_struct_into[T](r, ptr)
    else:
        comptime assert False, (
            "deserialize_json: unsupported field type " + reflect[T].name()
        )


def _parse_struct_into[
    T: AnyType, o: ImmOrigin, po: MutOrigin
](mut r: JsonReader[o], ptr: Pointer[T, po]) raises:
    """Fill a struct's fields from a JSON object.

    Field matching is a comptime-unrolled comparison of the key's
    bytes against each name, so no key is ever materialized as a
    `String` merely to be compared. A name is a Mojo identifier, so
    the comparison is a length check and a short memcmp.

    Absent fields are the reason for the `seen` bitmask: a missing
    `Optional` is `None`, and a missing anything else names itself in
    the error rather than leaving the struct half-built. The same mask
    drives the cleanup when a later field raises -- the fields already
    written have to be destroyed, or a partially filled struct leaks.

    A duplicate key keeps the first value, matching what `Value`
    lookup does, and an unrecognized key is skipped rather than
    refused: a reader that fails on a field it was not told about
    cannot read a document written by a newer version of its own
    schema.
    """
    comptime field_count = reflect[T].field_count()
    comptime field_names = reflect[T].field_names()
    comptime field_types = reflect[T].field_types()
    comptime assert (
        field_count <= 64
    ), "deserialize_json: at most 64 fields per struct"

    ref target = ptr[]
    var seen: UInt64 = 0

    r.expect_object_begin()

    # Optimistic in-order fast path: when keys arrive in struct declaration
    # order (canonical serialized JSON), match each field with one comptime
    # SWAR compare and zero loop/dispatch overhead. Any out-of-order,
    # escaped, unknown, or trailing key calls the @no_inline cold fallback.
    comptime for idx in range(field_count):
        var has_member: Bool
        try:
            has_member = r.next_member(idx == 0)
        except e:
            _destroy_written[T](target, seen)
            raise e^
        if not has_member:
            _finish_missing_fields[T](target, seen)
            return
        var key: KeySpan
        try:
            key = r.read_key()
        except e:
            _destroy_written[T](target, seen)
            raise e^
        comptime field_name = field_names[idx]
        comptime field_type = field_types[idx]
        if not key.escaped and r.key_matches[field_name](key):
            ref field = reflect[T].field_ref[idx](target)
            try:
                _parse_into[field_type](
                    r,
                    Pointer(to=field).unsafe_bitcast[field_type](),
                )
            except e:
                _destroy_written[T](target, seen)
                raise Error("field '" + String(field_name) + "': " + String(e))
            seen |= UInt64(1) << UInt64(idx)
        else:
            _parse_struct_fallback[T](r, ptr, seen, key, True)
            return

    var has_more: Bool
    try:
        has_more = r.next_member(field_count == 0)
    except e:
        _destroy_written[T](target, seen)
        raise e^
    if not has_more:
        return
    var extra_key: KeySpan
    try:
        extra_key = r.read_key()
    except e:
        _destroy_written[T](target, seen)
        raise e^
    _parse_struct_fallback[T](r, ptr, seen, extra_key, True)


@no_inline
def _parse_struct_fallback[
    T: AnyType, o: ImmOrigin, po: MutOrigin
](
    mut r: JsonReader[o],
    ptr: Pointer[T, po],
    var seen: UInt64,
    var pending_key: KeySpan,
    var has_pending: Bool,
) raises:
    """Cold fallback for out-of-order, escaped, duplicate, or extra keys."""
    comptime field_count = reflect[T].field_count()
    comptime field_names = reflect[T].field_names()
    comptime field_types = reflect[T].field_types()
    ref target = ptr[]

    while True:
        var key: KeySpan
        if has_pending:
            key = pending_key
            has_pending = False
        else:
            var has_member: Bool
            try:
                has_member = r.next_member(False)
            except e:
                _destroy_written[T](target, seen)
                raise e^
            if not has_member:
                break
            try:
                key = r.read_key()
            except e:
                _destroy_written[T](target, seen)
                raise e^
        var matched = False
        comptime for idx in range(field_count):
            comptime field_name = field_names[idx]
            comptime field_type = field_types[idx]
            if not matched and (
                r.key_matches[field_name](
                    key
                ) if not key.escaped else r.key_equals(key, field_name)
            ):
                matched = True
                if (seen >> UInt64(idx)) & 1 != 0:
                    try:
                        _ = r.skip_value()
                    except e:
                        _destroy_written[T](target, seen)
                        raise e^
                else:
                    ref field = reflect[T].field_ref[idx](target)
                    try:
                        _parse_into[field_type](
                            r,
                            Pointer(to=field).unsafe_bitcast[field_type](),
                        )
                    except e:
                        _destroy_written[T](target, seen)
                        raise Error(
                            "field '" + String(field_name) + "': " + String(e)
                        )
                    seen |= UInt64(1) << UInt64(idx)
        if not matched:
            try:
                _ = r.skip_value()
            except e:
                _destroy_written[T](target, seen)
                raise e^

    _finish_missing_fields[T](target, seen)


@no_inline
def _finish_missing_fields[T: AnyType](mut target: T, var seen: UInt64) raises:
    """Fill absent `Optional` fields or raise on missing required fields."""
    comptime field_count = reflect[T].field_count()
    comptime field_names = reflect[T].field_names()
    comptime field_types = reflect[T].field_types()
    comptime all_present = (
        UInt64.max if field_count
        >= 64 else (UInt64(1) << UInt64(field_count)) - 1
    )
    if seen == all_present:
        return

    comptime for idx in range(field_count):
        comptime field_name = field_names[idx]
        comptime field_type = field_types[idx]
        if (seen >> UInt64(idx)) & 1 == 0:
            comptime if conforms_to(field_type, _JsonOptional):
                comptime O = downcast[field_type, _JsonOptional]
                ref field = reflect[T].field_ref[idx](target)
                O.json_absent(Pointer(to=field).unsafe_bitcast[O]())
                seen |= UInt64(1) << UInt64(idx)
            else:
                _destroy_written[T](target, seen)
                raise Error(
                    "missing required field '"
                    + String(field_name)
                    + "' for "
                    + reflect[T].name()
                )


@no_inline
def _destroy_written[T: AnyType](mut target: T, seen: UInt64):
    """Destroy the fields already filled, after a later one raised."""
    comptime field_types = reflect[T].field_types()
    comptime for idx in range(reflect[T].field_count()):
        comptime field_type = field_types[idx]
        if (seen >> UInt64(idx)) & 1 != 0:
            ref field = reflect[T].field_ref[idx](target)
            Pointer(to=field).unsafe_bitcast[
                downcast[field_type, _Base]
            ]().unsafe_deinit_pointee()


# ===================================================================
# Internal -- deserialization helpers
# ===================================================================


def _get_sized_int(json: Value, key: String, type_name: String) raises -> Int64:
    """Read an integer field as `Int64`, for the sized-integer arms.

    Factored out of the `Int64` arm so every width shares one code path
    and one error message. Narrower widths convert at the call site; the
    value is not range-checked, matching the existing `Int64` behaviour.

    Reads the child `Value` directly. This used to serialize the child
    subtree to a raw-JSON `String` and run a full parse over it to
    recover one integer.
    """
    var parsed = json[key]
    if not parsed.is_int():
        raise _field_type_error(key, type_name, parsed)
    return parsed.int_value()


def _deser_fill[T: AnyType](mut result: T, json: Value) raises:
    """Fill every field of *result* from the JSON object *json*.

    Uses ``downcast`` + ``Pointer`` to write deserialized
    values into reflected struct fields. The struct must already be
    default-initialized; old field values are destroyed before writing.
    """
    comptime field_count = reflect[T].field_count()
    comptime field_names = reflect[T].field_names()
    comptime field_types = reflect[T].field_types()

    comptime for idx in range(field_count):
        comptime field_name = field_names[idx]
        comptime field_type = field_types[idx]
        comptime field_type_name = reflect[field_type].name()
        var key = String(field_name)

        ref field = rebind[downcast[field_type, _Base]](
            reflect[T].field_ref[idx](result)
        )
        var ptr = Pointer(to=field)

        comptime if field_type_name == _STRING_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[String]().unsafe_write(get_string(json, key))
        elif field_type_name == _INT_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Int]().unsafe_write(get_int(json, key))
        elif field_type_name == _INT64_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Int64]().unsafe_write(
                _get_sized_int(json, key, "Int64")
            )
        elif field_type_name == _INT32_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Int32]().unsafe_write(
                Int32(_get_sized_int(json, key, "Int32"))
            )
        elif field_type_name == _INT16_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Int16]().unsafe_write(
                Int16(_get_sized_int(json, key, "Int16"))
            )
        elif field_type_name == _INT8_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Int8]().unsafe_write(
                Int8(_get_sized_int(json, key, "Int8"))
            )
        elif field_type_name == _UINT64_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[UInt64]().unsafe_write(
                UInt64(_get_sized_int(json, key, "UInt64"))
            )
        elif field_type_name == _UINT32_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[UInt32]().unsafe_write(
                UInt32(_get_sized_int(json, key, "UInt32"))
            )
        elif field_type_name == _UINT16_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[UInt16]().unsafe_write(
                UInt16(_get_sized_int(json, key, "UInt16"))
            )
        elif field_type_name == _UINT8_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[UInt8]().unsafe_write(
                UInt8(_get_sized_int(json, key, "UInt8"))
            )
        elif field_type_name == _BOOL_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Bool]().unsafe_write(get_bool(json, key))
        elif field_type == Float64:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Float64]().unsafe_write(get_float(json, key))
        elif field_type == Float32:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Float32]().unsafe_write(
                Float32(get_float(json, key))
            )
        elif field_type_name == _VALUE_NAME:
            ptr.unsafe_deinit_pointee()
            var v = json[key]
            ptr.unsafe_bitcast[Value]().unsafe_write(v^)
        # ----- Optional scalars -----
        elif field_type_name == _OPT_INT_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Optional[Int]]().unsafe_write(
                _deser_opt_int(json, key)
            )
        elif field_type_name == _OPT_STRING_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Optional[String]]().unsafe_write(
                _deser_opt_string(json, key)
            )
        elif field_type_name == _OPT_FLOAT64_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Optional[Float64]]().unsafe_write(
                _deser_opt_float64(json, key)
            )
        elif field_type_name == _OPT_BOOL_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Optional[Bool]]().unsafe_write(
                _deser_opt_bool(json, key)
            )
        # ----- List scalars -----
        elif field_type_name == _LIST_INT_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[Int]]().unsafe_write(
                _deser_list_int(json, key)
            )
        elif field_type_name == _LIST_STRING_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[String]]().unsafe_write(
                _deser_list_string(json, key)
            )
        elif field_type_name == _LIST_FLOAT64_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[Float64]]().unsafe_write(
                _deser_list_float64(json, key)
            )
        elif field_type_name == _LIST_BOOL_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[Bool]]().unsafe_write(
                _deser_list_bool(json, key)
            )
        # ----- Combinator types: Dict, nested List, Optional<->List combos. -----
        elif field_type_name == _DICT_STRING_INT_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Dict[String, Int]]().unsafe_write(
                _deser_dict_string_int(json, key)
            )
        elif field_type_name == _DICT_STRING_STRING_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Dict[String, String]]().unsafe_write(
                _deser_dict_string_string(json, key)
            )
        elif field_type_name == _DICT_STRING_FLOAT64_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Dict[String, Float64]]().unsafe_write(
                _deser_dict_string_float64(json, key)
            )
        elif field_type_name == _DICT_STRING_BOOL_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Dict[String, Bool]]().unsafe_write(
                _deser_dict_string_bool(json, key)
            )
        elif field_type_name == _LIST_OPT_INT_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[Optional[Int]]]().unsafe_write(
                _deser_list_opt_int(json, key)
            )
        elif field_type_name == _LIST_OPT_STRING_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[Optional[String]]]().unsafe_write(
                _deser_list_opt_string(json, key)
            )
        elif field_type_name == _OPT_LIST_INT_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Optional[List[Int]]]().unsafe_write(
                _deser_opt_list_int(json, key)
            )
        elif field_type_name == _OPT_LIST_STRING_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[Optional[List[String]]]().unsafe_write(
                _deser_opt_list_string(json, key)
            )
        elif field_type_name == _LIST_LIST_INT_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[List[Int]]]().unsafe_write(
                _deser_list_list_int(json, key)
            )
        elif field_type_name == _LIST_LIST_STRING_NAME:
            ptr.unsafe_deinit_pointee()
            ptr.unsafe_bitcast[List[List[String]]]().unsafe_write(
                _deser_list_list_string(json, key)
            )
        elif field_type_name.startswith("List["):
            # A `List` is itself a struct, so without this arm a
            # `List[MyStruct]` field reached the nested-struct arm below
            # and failed with the misleading "expected object, got
            # array". The serialize direction now handles any element
            # type via retroactive conformance (see `_JsonEmit`); the
            # read direction needs more than emission -- it has to
            # construct and fill the list -- so it still declines
            # explicitly rather than guessing.
            raise Error(
                "deserialize_json: unsupported list element type for '"
                + key
                + "' ("
                + String(field_type_name)
                + "). Serialization handles any list element type; the"
                + " deserialize side does not yet, because filling a"
                + " List[E] in place needs E to be default-constructible"
                + " and writable through a reflected field pointer."
                + " Reflection covers List[Int|Int64|String|Float64|Bool],"
                + " List[Optional[Int|String]] and List[List[Int|String]];"
                + " for other element types implement JsonDeserializable"
                + " on the containing struct."
            )
        # ----- Nested struct (fill existing default in-place) -----
        elif reflect[field_type].is_struct():
            var sub_json = json[key]
            if not sub_json.is_object():
                raise _field_type_error(key, "object", sub_json)
            _deser_fill[field_type](
                ptr.unsafe_bitcast[field_type]()[], sub_json
            )
        else:
            raise Error(
                "Unsupported field type for '"
                + key
                + "': "
                + String(field_type_name)
            )


# --- Optional deserialization ---


def _deser_opt_int(json: Value, key: String) raises -> Optional[Int]:
    if not _has_key(json, key) or _is_null_field(json, key):
        return None
    return get_int(json, key)


def _deser_opt_string(json: Value, key: String) raises -> Optional[String]:
    if not _has_key(json, key) or _is_null_field(json, key):
        return None
    return get_string(json, key)


def _deser_opt_float64(json: Value, key: String) raises -> Optional[Float64]:
    if not _has_key(json, key) or _is_null_field(json, key):
        return None
    return get_float(json, key)


def _deser_opt_bool(json: Value, key: String) raises -> Optional[Bool]:
    if not _has_key(json, key) or _is_null_field(json, key):
        return None
    return get_bool(json, key)


# --- List deserialization ---


def _deser_list_int(json: Value, key: String) raises -> List[Int]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var items = arr.array_items()
    var result = List[Int]()
    for i in range(len(items)):
        if not items[i].is_int():
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected int, got "
                + _type_label(items[i])
            )
        result.append(Int(items[i].int_value()))
    return result^


def _deser_list_string(json: Value, key: String) raises -> List[String]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var items = arr.array_items()
    var result = List[String]()
    for i in range(len(items)):
        if not items[i].is_string():
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected string, got "
                + _type_label(items[i])
            )
        result.append(items[i].string_value())
    return result^


def _deser_list_float64(json: Value, key: String) raises -> List[Float64]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var items = arr.array_items()
    var result = List[Float64]()
    for i in range(len(items)):
        if items[i].is_float():
            result.append(items[i].float_value())
        elif items[i].is_int():
            result.append(Float64(items[i].int_value()))
        else:
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected number, got "
                + _type_label(items[i])
            )
    return result^


def _deser_list_bool(json: Value, key: String) raises -> List[Bool]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var items = arr.array_items()
    var result = List[Bool]()
    for i in range(len(items)):
        if not items[i].is_bool():
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected bool, got "
                + _type_label(items[i])
            )
        result.append(items[i].bool_value())
    return result^


# --- Dict[String, T] deserialization ---


def _deser_dict_string_int(
    json: Value, key: String
) raises -> Dict[String, Int]:
    var obj = json[key]
    if not obj.is_object():
        raise _field_type_error(key, "object", obj)
    var result = Dict[String, Int]()
    var keys = obj.object_keys()
    for i in range(len(keys)):
        var k = keys[i]
        var v = obj[k]
        if not v.is_int():
            raise Error(
                "Value at '"
                + key
                + "."
                + k
                + "' expected int, got "
                + _type_label(v)
            )
        result[k] = Int(v.int_value())
    return result^


def _deser_dict_string_string(
    json: Value, key: String
) raises -> Dict[String, String]:
    var obj = json[key]
    if not obj.is_object():
        raise _field_type_error(key, "object", obj)
    var result = Dict[String, String]()
    var keys = obj.object_keys()
    for i in range(len(keys)):
        var k = keys[i]
        var v = obj[k]
        if not v.is_string():
            raise Error(
                "Value at '"
                + key
                + "."
                + k
                + "' expected string, got "
                + _type_label(v)
            )
        result[k] = v.string_value()
    return result^


def _deser_dict_string_float64(
    json: Value, key: String
) raises -> Dict[String, Float64]:
    var obj = json[key]
    if not obj.is_object():
        raise _field_type_error(key, "object", obj)
    var result = Dict[String, Float64]()
    var keys = obj.object_keys()
    for i in range(len(keys)):
        var k = keys[i]
        var v = obj[k]
        if v.is_float():
            result[k] = v.float_value()
        elif v.is_int():
            result[k] = Float64(v.int_value())
        else:
            raise Error(
                "Value at '"
                + key
                + "."
                + k
                + "' expected number, got "
                + _type_label(v)
            )
    return result^


def _deser_dict_string_bool(
    json: Value, key: String
) raises -> Dict[String, Bool]:
    var obj = json[key]
    if not obj.is_object():
        raise _field_type_error(key, "object", obj)
    var result = Dict[String, Bool]()
    var keys = obj.object_keys()
    for i in range(len(keys)):
        var k = keys[i]
        var v = obj[k]
        if not v.is_bool():
            raise Error(
                "Value at '"
                + key
                + "."
                + k
                + "' expected bool, got "
                + _type_label(v)
            )
        result[k] = v.bool_value()
    return result^


# --- List[Optional[T]] deserialization ---


def _deser_list_opt_int(json: Value, key: String) raises -> List[Optional[Int]]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var items = arr.array_items()
    var result = List[Optional[Int]]()
    for i in range(len(items)):
        if items[i].is_null():
            result.append(None)
        elif items[i].is_int():
            result.append(Int(items[i].int_value()))
        else:
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected int or null, got "
                + _type_label(items[i])
            )
    return result^


def _deser_list_opt_string(
    json: Value, key: String
) raises -> List[Optional[String]]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var items = arr.array_items()
    var result = List[Optional[String]]()
    for i in range(len(items)):
        if items[i].is_null():
            result.append(None)
        elif items[i].is_string():
            result.append(items[i].string_value())
        else:
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected string or null, got "
                + _type_label(items[i])
            )
    return result^


# --- Optional[List[T]] deserialization ---


def _deser_opt_list_int(json: Value, key: String) raises -> Optional[List[Int]]:
    if not _has_key(json, key) or _is_null_field(json, key):
        return None
    return _deser_list_int(json, key)


def _deser_opt_list_string(
    json: Value, key: String
) raises -> Optional[List[String]]:
    if not _has_key(json, key) or _is_null_field(json, key):
        return None
    return _deser_list_string(json, key)


# --- List[List[T]] deserialization ---


def _deser_list_list_int(json: Value, key: String) raises -> List[List[Int]]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var outer = arr.array_items()
    var result = List[List[Int]]()
    for i in range(len(outer)):
        if not outer[i].is_array():
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected array, got "
                + _type_label(outer[i])
            )
        var inner = outer[i].array_items()
        var row = List[Int]()
        for j in range(len(inner)):
            if not inner[j].is_int():
                raise Error(
                    "Element ["
                    + String(i)
                    + "]["
                    + String(j)
                    + "] of '"
                    + key
                    + "' expected int, got "
                    + _type_label(inner[j])
                )
            row.append(Int(inner[j].int_value()))
        result.append(row^)
    return result^


def _deser_list_list_string(
    json: Value, key: String
) raises -> List[List[String]]:
    var arr = json[key]
    if not arr.is_array():
        raise _field_type_error(key, "array", arr)
    var outer = arr.array_items()
    var result = List[List[String]]()
    for i in range(len(outer)):
        if not outer[i].is_array():
            raise Error(
                "Element "
                + String(i)
                + " of '"
                + key
                + "' expected array, got "
                + _type_label(outer[i])
            )
        var inner = outer[i].array_items()
        var row = List[String]()
        for j in range(len(inner)):
            if not inner[j].is_string():
                raise Error(
                    "Element ["
                    + String(i)
                    + "]["
                    + String(j)
                    + "] of '"
                    + key
                    + "' expected string, got "
                    + _type_label(inner[j])
                )
            row.append(inner[j].string_value())
        result.append(row^)
    return result^


# ===================================================================
# Utilities
# ===================================================================


def _has_key(json: Value, key: String) -> Bool:
    """Check whether a JSON object contains *key*."""
    if not json.is_object():
        return False
    var keys = json.object_keys()
    for i in range(len(keys)):
        if keys[i] == key:
            return True
    return False


def _is_null_field(json: Value, key: String) -> Bool:
    """Return True if the field is missing or its raw value is ``null``."""
    try:
        return json[key].is_null()
    except:
        return True


def _type_label(v: Value) -> String:
    """Human-readable label for the JSON type of *v*."""
    if v.is_null():
        return "null"
    elif v.is_bool():
        return "bool"
    elif v.is_int():
        return "int"
    elif v.is_float():
        return "float"
    elif v.is_string():
        return "string"
    elif v.is_array():
        return "array"
    elif v.is_object():
        return "object"
    return "unknown"


def _field_type_error(field: String, expected: String, got: Value) -> Error:
    """Build a descriptive error for a type mismatch on a field."""
    return Error(
        "Field '"
        + field
        + "' expected "
        + expected
        + ", got "
        + _type_label(got)
    )
