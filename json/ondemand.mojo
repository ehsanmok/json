"""High-level zero-copy On-Demand JSON API.

`OnDemandDocument`, `OnDemandRef`, `OnDemandValue`, `OnDemandObject`, and
`OnDemandArray` navigate JSON bytes directly using the fused 64-byte SIMD
Stage-1 structural index without building a DOM `Document` tape, string
pools, or `ArcPointer` refcounts.

Architecture (matching `simdjson::ondemand`):
  - Constructing an `OnDemandDocument` (or calling `Parser.iterate`) runs
    fused 64-byte SIMD Stage 1 once, simultaneously indexing structural
    tokens, validating UTF-8 across the entire input, detecting unescaped
    control characters inside strings, detecting unterminated strings,
    and stamping `POS_HAS_ESCAPE` on escaped strings.
  - Skipping unwanted containers (`find_field`, `at`, `raw_json`, array
    and object iteration) walks the Stage-1 structural index in
    O(structurals) while verifying balanced `{}` / `[]` nesting — zero
    number parsing, zero literal checks, and zero per-byte escape FSM.
  - Every accessed scalar, string, key, or decoded struct is strictly
    validated against RFC 8259. Clean strings return zero-copy
    `StringSpan[origin]` slices directly into the input buffer.
  - Calling `doc.validate()` enforces full strict RFC 8259 validation
    across the entire document (including unvisited subtrees and trailing
    content).

Example:
    ```mojo
    from json import on_demand

    var payload = '{"users":[{"name":"Ada","score":99.5}]}'
    var doc = on_demand(payload)
    var name = doc["users"][0]["name"].string_span()
    var score = doc["users"][0]["score"].as_float()
    ```
"""

from std.collections import Optional
from std.memory import MaybeUninit

from .cpu.stage1 import parse_structural_simd_fused
from .cpu.stage1_scalar import (
    POS_HAS_ESCAPE,
    POS_OFFSET_MASK,
    StructuralIndex,
)
from .cpu.validate import is_ws
from .errors import parse_error
from .pointer import index_value, parse_pointer
from .reader import JsonReader, KeySpan
from .reflection import _Base, _parse_into
from .unicode import unescape_json_string_span


comptime _ERR_INVALID_UTF8: UInt8 = 1
comptime _ERR_CONTROL_IN_STR: UInt8 = 2
comptime _ERR_UNCLOSED_STR: UInt8 = 4


@always_inline
def _stage1_err_flags(index: StructuralIndex) -> UInt8:
    var flags: UInt8 = 0
    if index.has_invalid_utf8:
        flags |= _ERR_INVALID_UTF8
    if index.has_control_in_string:
        flags |= _ERR_CONTROL_IN_STR
    if index.has_unclosed_string:
        flags |= _ERR_UNCLOSED_STR
    return flags


@no_inline
def _raise_stage1_error(data: Span[UInt8, _], err_flags: UInt8) raises:
    if (err_flags & _ERR_UNCLOSED_STR) != 0:
        raise parse_error("unterminated string", data, len(data))
    if (err_flags & _ERR_CONTROL_IN_STR) != 0:
        raise parse_error("unescaped control character in string", data, 0)
    raise parse_error("invalid UTF-8 in JSON input", data, 0)


@always_inline
def _bytes_eq(
    data: Span[UInt8, _], start: Int, end: Int, wanted: Span[UInt8, _]
) -> Bool:
    """Zero-allocation byte comparison between `data[start:end]` and `wanted`.
    """
    var n = len(wanted)
    if end - start != n:
        return False
    var a = data.unsafe_ptr().unsafe_offset(start)
    var b = wanted.unsafe_ptr()
    var i = 0
    while i + 8 <= n:
        if (
            a.unsafe_load[width=8, alignment=1](i)
            .ne(b.unsafe_load[width=8, alignment=1](i))
            .reduce_or()
        ):
            return False
        i += 8
    while i < n:
        if a.unsafe_offset(i)[] != b.unsafe_offset(i)[]:
            return False
        i += 1
    return True


def _has_backslash(data: Span[UInt8, _], start: Int, end: Int) -> Bool:
    var ptr = data.unsafe_ptr()
    for i in range(start, end):
        if ptr[unsafe_offset=i] == UInt8(ord("\\")):
            return True
    return False


def _key_matches_span(
    data: Span[UInt8, _], key: KeySpan, wanted: Span[UInt8, _]
) -> Bool:
    """Whether `key` equals `wanted`, unescaping only when `key.escaped`."""
    if not key.escaped:
        return _bytes_eq(data, key.start, key.end, wanted)
    var expanded = unescape_json_string_span(data, key.start, key.end)
    if len(expanded) != len(wanted):
        return False
    for i in range(len(wanted)):
        if expanded[i] != wanted[i]:
            return False
    return True


@always_inline
def _read_indexed_key(
    data: Span[UInt8, _],
    positions: Span[UInt32, _],
    mut pos_idx: Int,
    has_escape_flags: Bool,
) raises -> KeySpan:
    """Read an object key and its following `:` from the Stage-1 index.

    Assumes `_check_stage1()` has already verified `not has_unclosed_string`,
    so every opening quote at `pos_idx` has its matching closing quote at
    `pos_idx + 1`.
    """
    var npos = len(positions)
    if pos_idx >= npos:
        raise parse_error("expected object key", data, len(data))
    var ptr = data.unsafe_ptr()
    var pos_ptr = positions.unsafe_ptr()
    var raw_k = pos_ptr[unsafe_offset=pos_idx]
    var k_open = Int(raw_k & POS_OFFSET_MASK)
    if ptr[unsafe_offset=k_open] != UInt8(ord('"')):
        raise parse_error("expected string key", data, k_open)
    var k_close = Int(pos_ptr[unsafe_offset=pos_idx + 1])
    pos_idx += 2

    if pos_idx >= npos:
        raise parse_error("expected ':' after object key", data, len(data))
    var colon_off = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
    if ptr[unsafe_offset=colon_off] != UInt8(ord(":")):
        raise parse_error("expected ':' after object key", data, colon_off)
    pos_idx += 1
    if pos_idx >= npos:
        raise parse_error("missing value after ':'", data, colon_off)

    var escaped = (
        (raw_k & POS_HAS_ESCAPE) != 0
    ) if has_escape_flags else _has_backslash(data, k_open + 1, k_close)
    return KeySpan(k_open + 1, k_close, escaped)


def _skip_indexed_container(
    data: Span[UInt8, _],
    positions: Span[UInt32, _],
    start_idx: Int,
    open_byte: UInt8,
) raises -> Int:
    """Skip a `{...}` or `[...]` value using the Stage-1 structural index.

    Uses a branchless dual-counter (`brace_d`, `brack_d`) loop with a single
    `(brace_d | brack_d) <= 0` exit/error check so non-bracket tokens incur
    zero branch mispredictions while mismatched delimiters are still caught.
    """
    var npos = len(positions)
    var ptr = data.unsafe_ptr()
    var pos_ptr = positions.unsafe_ptr()
    var brace_d = Int(open_byte == UInt8(ord("{")))
    var brack_d = Int(open_byte == UInt8(ord("[")))
    var idx = start_idx + 1

    while idx < npos:
        var b = ptr[
            unsafe_offset=Int(pos_ptr[unsafe_offset=idx] & POS_OFFSET_MASK)
        ]
        idx += 1
        brace_d += Int(b == UInt8(ord("{"))) - Int(b == UInt8(ord("}")))
        brack_d += Int(b == UInt8(ord("["))) - Int(b == UInt8(ord("]")))
        if (brace_d | brack_d) <= 0:
            if brace_d == 0 and brack_d == 0:
                return idx
            var err_off = Int(pos_ptr[unsafe_offset=idx - 1] & POS_OFFSET_MASK)
            raise parse_error("mismatched closing delimiter", data, err_off)

    var start_off = Int(pos_ptr[unsafe_offset=start_idx] & POS_OFFSET_MASK)
    raise parse_error("unterminated container", data, start_off)


@always_inline
def _skip_indexed_value(
    data: Span[UInt8, _], positions: Span[UInt32, _], start_idx: Int
) raises -> Int:
    """Skip one JSON value starting at `start_idx` in `positions`.

    Returns the next `pos_idx` immediately after the value.
    """
    var npos = len(positions)
    if start_idx >= npos:
        raise parse_error("unexpected end of input", data, len(data))
    var ptr = data.unsafe_ptr()
    var pos_ptr = positions.unsafe_ptr()
    var off = Int(pos_ptr[unsafe_offset=start_idx] & POS_OFFSET_MASK)
    var c = ptr[unsafe_offset=off]
    if c == UInt8(ord('"')):
        return start_idx + 2
    if c == UInt8(ord("{")) or c == UInt8(ord("[")):
        return _skip_indexed_container(data, positions, start_idx, c)
    if (
        c == UInt8(ord(","))
        or c == UInt8(ord(":"))
        or c == UInt8(ord("}"))
        or c == UInt8(ord("]"))
    ):
        raise parse_error("unexpected structural token", data, off)
    return start_idx + 1


@always_inline
def _next_indexed_member(
    data: Span[UInt8, _],
    positions: Span[UInt32, _],
    mut pos_idx: Int,
    first: Bool,
) raises -> Bool:
    """Advance object cursor to the next member key, or return False at `}`."""
    var npos = len(positions)
    if pos_idx >= npos:
        raise parse_error("unterminated object", data, len(data))
    var ptr = data.unsafe_ptr()
    var pos_ptr = positions.unsafe_ptr()
    var off = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
    var b = ptr[unsafe_offset=off]
    if first:
        if b == UInt8(ord("}")):
            pos_idx += 1
            return False
        if b == UInt8(ord(",")):
            raise parse_error("leading comma in object", data, off)
        return True
    if b == UInt8(ord("}")):
        pos_idx += 1
        return False
    if b != UInt8(ord(",")):
        raise parse_error("expected ',' or '}' in object", data, off)
    pos_idx += 1
    if pos_idx >= npos:
        raise parse_error("trailing comma in object", data, off)
    var next_off = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
    if ptr[unsafe_offset=next_off] == UInt8(ord("}")):
        raise parse_error("trailing comma in object", data, off)
    return True


@always_inline
def _next_indexed_element(
    data: Span[UInt8, _],
    positions: Span[UInt32, _],
    mut pos_idx: Int,
    first: Bool,
) raises -> Bool:
    """Advance array cursor to the next element, or return False at `]`."""
    var npos = len(positions)
    if pos_idx >= npos:
        raise parse_error("unterminated array", data, len(data))
    var ptr = data.unsafe_ptr()
    var pos_ptr = positions.unsafe_ptr()
    var off = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
    var b = ptr[unsafe_offset=off]
    if first:
        if b == UInt8(ord("]")):
            pos_idx += 1
            return False
        if b == UInt8(ord(",")):
            raise parse_error("leading comma in array", data, off)
        return True
    if b == UInt8(ord("]")):
        pos_idx += 1
        return False
    if b != UInt8(ord(",")):
        raise parse_error("expected ',' or ']' in array", data, off)
    pos_idx += 1
    if pos_idx >= npos:
        raise parse_error("trailing comma in array", data, off)
    var next_off = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
    var nb = ptr[unsafe_offset=next_off]
    if nb == UInt8(ord("]")):
        raise parse_error("trailing comma in array", data, off)
    if nb == UInt8(ord(",")):
        raise parse_error(
            "empty element between commas in array", data, next_off
        )
    return True


struct OnDemandField[origin: ImmOrigin, idx_origin: ImmOrigin](
    Copyable, ImplicitlyCopyable, Movable
):
    """One `(key, value)` member yielded while iterating an `OnDemandObject`."""

    var _data: Span[UInt8, Self.origin]
    var _positions: Span[UInt32, Self.idx_origin]
    var _key: KeySpan
    var _val_idx: Int
    var _err_flags: UInt8
    var _has_escape_flags: Bool

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        positions: Span[UInt32, Self.idx_origin],
        key: KeySpan,
        val_idx: Int,
        err_flags: UInt8,
        has_escape_flags: Bool,
    ):
        self._data = data
        self._positions = positions
        self._key = key
        self._val_idx = val_idx
        self._err_flags = err_flags
        self._has_escape_flags = has_escape_flags

    @always_inline
    def is_escaped_key(self) -> Bool:
        """True if the raw key contained JSON backslash escapes."""
        return self._key.escaped

    @always_inline
    def key_span(self) raises -> StringSpan[Self.origin]:
        """Zero-copy `StringSpan` of an unescaped object key.

        Raises if the key contains escapes; use `key_string()` for escaped keys.
        """
        if self._key.escaped:
            raise parse_error(
                "key contains escapes; call key_string() instead of key_span()",
                self._data,
                self._key.start,
            )
        return StringSpan[Self.origin](
            unsafe_from_utf8=self._data[self._key.start : self._key.end]
        )

    def key_string(self) -> String:
        """Key text as an owned `String`, unescaping when needed."""
        if not self._key.escaped:
            return String(
                unsafe_from_utf8=self._data[self._key.start : self._key.end]
            )
        var expanded = unescape_json_string_span(
            self._data, self._key.start, self._key.end
        )
        return String(unsafe_from_utf8=expanded)

    @always_inline
    def key_equals(self, name: StringSpan[_]) -> Bool:
        """Zero-allocation check whether this field's key equals `name`."""
        return _key_matches_span(self._data, self._key, name.as_bytes())

    @always_inline
    def key_equals(self, name: String) -> Bool:
        return self.key_equals(StringSpan(name))

    @always_inline
    def value(self) -> OnDemandValue[Self.origin, Self.idx_origin]:
        """Borrowed `OnDemandValue` positioned at this member's value."""
        return OnDemandValue[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            self._val_idx,
            self._err_flags,
            self._has_escape_flags,
        )


struct OnDemandArrayIter[origin: ImmOrigin, idx_origin: ImmOrigin](
    Copyable, Iterator, Movable
):
    """Forward O(structurals) iterator over an `OnDemandArray`'s elements."""

    comptime Element = OnDemandValue[Self.origin, Self.idx_origin]

    var _data: Span[UInt8, Self.origin]
    var _positions: Span[UInt32, Self.idx_origin]
    var _pos_idx: Int
    var _first: Bool
    var _done: Bool
    var _err_flags: UInt8
    var _has_escape_flags: Bool

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        positions: Span[UInt32, Self.idx_origin],
        after_lbracket_idx: Int,
        err_flags: UInt8,
        has_escape_flags: Bool,
    ):
        self._data = data
        self._positions = positions
        self._pos_idx = after_lbracket_idx
        self._first = True
        self._done = False
        self._err_flags = err_flags
        self._has_escape_flags = has_escape_flags

    @always_inline
    def __iter__(self) -> Self:
        return self.copy()

    @always_inline
    def __has_next__(self) -> Bool:
        return not self._done

    def __next__(
        mut self,
    ) raises StopIteration -> OnDemandValue[Self.origin, Self.idx_origin]:
        if self._done or self._err_flags != 0:
            self._done = True
            raise StopIteration()
        try:
            if not _next_indexed_element(
                self._data, self._positions, self._pos_idx, self._first
            ):
                self._done = True
                raise StopIteration()
            self._first = False
            var elem_idx = self._pos_idx
            self._pos_idx = _skip_indexed_value(
                self._data, self._positions, elem_idx
            )
            return OnDemandValue[Self.origin, Self.idx_origin](
                self._data,
                self._positions,
                elem_idx,
                self._err_flags,
                self._has_escape_flags,
            )
        except StopIteration:
            raise StopIteration()
        except:
            self._done = True
            raise StopIteration()


struct OnDemandArray[origin: ImmOrigin, idx_origin: ImmOrigin](
    Copyable, Movable
):
    """Zero-copy forward view over a JSON array backed by the Stage-1 index.

    Supports both `for item in arr:` iteration and raising `next_value()`
    iteration (which propagates structural / RFC 8259 errors).
    """

    var _data: Span[UInt8, Self.origin]
    var _positions: Span[UInt32, Self.idx_origin]
    var _start_idx: Int
    var _pos_idx: Int
    var _first: Bool
    var _done: Bool
    var _err_flags: UInt8
    var _has_escape_flags: Bool

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        positions: Span[UInt32, Self.idx_origin],
        after_lbracket_idx: Int,
        err_flags: UInt8,
        has_escape_flags: Bool,
    ):
        self._data = data
        self._positions = positions
        self._start_idx = after_lbracket_idx
        self._pos_idx = after_lbracket_idx
        self._first = True
        self._done = False
        self._err_flags = err_flags
        self._has_escape_flags = has_escape_flags

    @always_inline
    def reset(mut self):
        """Rewind cursor back to the first array element."""
        self._pos_idx = self._start_idx
        self._first = True
        self._done = False

    @always_inline
    def __iter__(self) -> OnDemandArrayIter[Self.origin, Self.idx_origin]:
        return OnDemandArrayIter[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            self._start_idx,
            self._err_flags,
            self._has_escape_flags,
        )

    def next_value(
        mut self,
    ) raises -> Optional[OnDemandValue[Self.origin, Self.idx_origin]]:
        """Advance to the next element, raising on malformed JSON.

        Returns `None` when the closing `]` is reached.
        """
        if self._err_flags != 0:
            _raise_stage1_error(self._data, self._err_flags)
        if self._done:
            return None
        if not _next_indexed_element(
            self._data, self._positions, self._pos_idx, self._first
        ):
            self._done = True
            return None
        self._first = False
        var elem_idx = self._pos_idx
        self._pos_idx = _skip_indexed_value(
            self._data, self._positions, elem_idx
        )
        return OnDemandValue[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            elem_idx,
            self._err_flags,
            self._has_escape_flags,
        )

    def at(
        self, index: Int
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        """Return the element at `index`, skipping earlier elements via the
        Stage-1 structural index."""
        if self._err_flags != 0:
            _raise_stage1_error(self._data, self._err_flags)
        if index < 0:
            var off = Int(
                self._positions[self._start_idx] & POS_OFFSET_MASK
            ) if self._start_idx < len(self._positions) else len(self._data)
            raise parse_error("negative array index", self._data, off)
        var cur_idx = self._start_idx
        var first = True
        var elem_num = 0
        while _next_indexed_element(
            self._data, self._positions, cur_idx, first
        ):
            first = False
            if elem_num == index:
                return OnDemandValue[Self.origin, Self.idx_origin](
                    self._data,
                    self._positions,
                    cur_idx,
                    self._err_flags,
                    self._has_escape_flags,
                )
            cur_idx = _skip_indexed_value(self._data, self._positions, cur_idx)
            elem_num += 1
        var off = Int(
            self._positions[self._start_idx] & POS_OFFSET_MASK
        ) if self._start_idx < len(self._positions) else len(self._data)
        raise parse_error(
            "array index " + String(index) + " out of range",
            self._data,
            off,
        )

    @always_inline
    def __getitem__(
        self, index: Int
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.at(index)


struct OnDemandObjectIter[origin: ImmOrigin, idx_origin: ImmOrigin](
    Copyable, Iterator, Movable
):
    """Forward O(structurals) iterator over an `OnDemandObject`'s members."""

    comptime Element = OnDemandField[Self.origin, Self.idx_origin]

    var _data: Span[UInt8, Self.origin]
    var _positions: Span[UInt32, Self.idx_origin]
    var _pos_idx: Int
    var _first: Bool
    var _done: Bool
    var _err_flags: UInt8
    var _has_escape_flags: Bool

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        positions: Span[UInt32, Self.idx_origin],
        after_lbrace_idx: Int,
        err_flags: UInt8,
        has_escape_flags: Bool,
    ):
        self._data = data
        self._positions = positions
        self._pos_idx = after_lbrace_idx
        self._first = True
        self._done = False
        self._err_flags = err_flags
        self._has_escape_flags = has_escape_flags

    @always_inline
    def __iter__(self) -> Self:
        return self.copy()

    @always_inline
    def __has_next__(self) -> Bool:
        return not self._done

    def __next__(
        mut self,
    ) raises StopIteration -> OnDemandField[Self.origin, Self.idx_origin]:
        if self._done or self._err_flags != 0:
            self._done = True
            raise StopIteration()
        try:
            if not _next_indexed_member(
                self._data, self._positions, self._pos_idx, self._first
            ):
                self._done = True
                raise StopIteration()
            self._first = False
            var key = _read_indexed_key(
                self._data,
                self._positions,
                self._pos_idx,
                self._has_escape_flags,
            )
            var val_idx = self._pos_idx
            self._pos_idx = _skip_indexed_value(
                self._data, self._positions, val_idx
            )
            return OnDemandField[Self.origin, Self.idx_origin](
                self._data,
                self._positions,
                key,
                val_idx,
                self._err_flags,
                self._has_escape_flags,
            )
        except StopIteration:
            raise StopIteration()
        except:
            self._done = True
            raise StopIteration()


struct OnDemandObject[origin: ImmOrigin, idx_origin: ImmOrigin](
    Copyable, Movable
):
    """Zero-copy cursor over a JSON object backed by the Stage-1 index.

    `find_field(name)` scans forward from the current cursor position (making
    in-order field lookups O(1) without rescanning earlier fields) and wraps
    around once from the object start if the requested field appeared earlier.
    """

    var _data: Span[UInt8, Self.origin]
    var _positions: Span[UInt32, Self.idx_origin]
    var _start_idx: Int
    var _pos_idx: Int
    var _first: Bool
    var _err_flags: UInt8
    var _has_escape_flags: Bool

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        positions: Span[UInt32, Self.idx_origin],
        after_lbrace_idx: Int,
        err_flags: UInt8,
        has_escape_flags: Bool,
    ):
        self._data = data
        self._positions = positions
        self._start_idx = after_lbrace_idx
        self._pos_idx = after_lbrace_idx
        self._first = True
        self._err_flags = err_flags
        self._has_escape_flags = has_escape_flags

    @always_inline
    def reset(mut self):
        """Rewind cursor back to the first object member."""
        self._pos_idx = self._start_idx
        self._first = True

    @always_inline
    def __iter__(self) -> OnDemandObjectIter[Self.origin, Self.idx_origin]:
        return OnDemandObjectIter[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            self._start_idx,
            self._err_flags,
            self._has_escape_flags,
        )

    @always_inline
    def items(self) -> OnDemandObjectIter[Self.origin, Self.idx_origin]:
        """Iterate `(key, value)` fields in document order."""
        return OnDemandObjectIter[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            self._start_idx,
            self._err_flags,
            self._has_escape_flags,
        )

    def next_field(
        mut self,
    ) raises -> Optional[OnDemandField[Self.origin, Self.idx_origin]]:
        """Advance to the next member, raising on malformed JSON.

        Returns `None` when the closing `}` is reached.
        """
        if self._err_flags != 0:
            _raise_stage1_error(self._data, self._err_flags)
        if not _next_indexed_member(
            self._data, self._positions, self._pos_idx, self._first
        ):
            return None
        self._first = False
        var key = _read_indexed_key(
            self._data,
            self._positions,
            self._pos_idx,
            self._has_escape_flags,
        )
        var val_idx = self._pos_idx
        self._pos_idx = _skip_indexed_value(
            self._data, self._positions, val_idx
        )
        return OnDemandField[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            key,
            val_idx,
            self._err_flags,
            self._has_escape_flags,
        )

    def find_field(
        mut self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        """Find a member by name, scanning forward first and wrapping once."""
        if self._err_flags != 0:
            _raise_stage1_error(self._data, self._err_flags)
        var wanted = key.as_bytes()
        var start_pos_idx = self._pos_idx
        var cur_idx = self._pos_idx
        var first = self._first
        while _next_indexed_member(self._data, self._positions, cur_idx, first):
            first = False
            var k = _read_indexed_key(
                self._data,
                self._positions,
                cur_idx,
                self._has_escape_flags,
            )
            var val_idx = cur_idx
            cur_idx = _skip_indexed_value(self._data, self._positions, val_idx)
            if _key_matches_span(self._data, k, wanted):
                self._pos_idx = cur_idx
                self._first = False
                return OnDemandValue[Self.origin, Self.idx_origin](
                    self._data,
                    self._positions,
                    val_idx,
                    self._err_flags,
                    self._has_escape_flags,
                )

        # Wrap around once if we started past the beginning of the object.
        if start_pos_idx != self._start_idx:
            cur_idx = self._start_idx
            first = True
            while cur_idx < start_pos_idx and _next_indexed_member(
                self._data, self._positions, cur_idx, first
            ):
                first = False
                var k = _read_indexed_key(
                    self._data,
                    self._positions,
                    cur_idx,
                    self._has_escape_flags,
                )
                var val_idx = cur_idx
                cur_idx = _skip_indexed_value(
                    self._data, self._positions, val_idx
                )
                if _key_matches_span(self._data, k, wanted):
                    self._pos_idx = cur_idx
                    self._first = False
                    return OnDemandValue[Self.origin, Self.idx_origin](
                        self._data,
                        self._positions,
                        val_idx,
                        self._err_flags,
                        self._has_escape_flags,
                    )

        var off = Int(
            self._positions[self._start_idx] & POS_OFFSET_MASK
        ) if self._start_idx < len(self._positions) else len(self._data)
        raise parse_error(
            "field '" + String(key) + "' not found", self._data, off
        )

    @always_inline
    def find_field(
        mut self, key: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        mut self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.find_field(key)

    @always_inline
    def __getitem__(
        mut self, key: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.find_field(StringSpan(key))


struct OnDemandValue[origin: ImmOrigin, idx_origin: ImmOrigin](
    Copyable, ImplicitlyCopyable, Movable
):
    """Lightweight zero-copy handle positioned at a JSON value in the Stage-1
    structural index.

    Nothing is parsed until an accessor is called. Clean strings return a
    `StringSpan[origin]` slice directly into the input buffer in O(1),
    containers are navigated or skipped in O(structurals), and any value can
    be decoded directly into a reflected struct via `.decode[T]()`.
    """

    var _data: Span[UInt8, Self.origin]
    var _positions: Span[UInt32, Self.idx_origin]
    var _pos_idx: Int
    var _err_flags: UInt8
    var _has_escape_flags: Bool

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        positions: Span[UInt32, Self.idx_origin],
        pos_idx: Int,
        err_flags: UInt8,
        has_escape_flags: Bool,
    ):
        self._data = data
        self._positions = positions
        self._pos_idx = pos_idx
        self._err_flags = err_flags
        self._has_escape_flags = has_escape_flags

    @always_inline
    def _check_stage1(self) raises:
        if self._err_flags != 0:
            _raise_stage1_error(self._data, self._err_flags)

    @always_inline
    def _byte_start(self) -> Int:
        if self._pos_idx < len(self._positions):
            return Int(
                self._positions.unsafe_ptr()[unsafe_offset=self._pos_idx]
                & POS_OFFSET_MASK
            )
        return len(self._data)

    @always_inline
    def _first_byte(self) -> UInt8:
        var off = self._byte_start()
        if off < len(self._data):
            return self._data.unsafe_ptr()[unsafe_offset=off]
        return UInt8(0)

    @always_inline
    def is_object(self) -> Bool:
        return self._first_byte() == UInt8(ord("{"))

    @always_inline
    def is_array(self) -> Bool:
        return self._first_byte() == UInt8(ord("["))

    @always_inline
    def is_string(self) -> Bool:
        return self._first_byte() == UInt8(ord('"'))

    @always_inline
    def is_bool(self) -> Bool:
        var c = self._first_byte()
        return c == UInt8(ord("t")) or c == UInt8(ord("f"))

    @always_inline
    def is_null(self) -> Bool:
        return self._first_byte() == UInt8(ord("n"))

    @always_inline
    def is_number(self) -> Bool:
        var c = self._first_byte()
        return c == UInt8(ord("-")) or (
            c >= UInt8(ord("0")) and c <= UInt8(ord("9"))
        )

    @always_inline
    def string_span(self) raises -> StringSpan[Self.origin]:
        """Return a zero-copy `StringSpan` for a clean JSON string in O(1).

        Raises if the value is not a string, is malformed, or contains
        backslash escapes (call `as_string()` when escapes may be present).
        """
        self._check_stage1()
        if self._pos_idx >= len(self._positions):
            raise parse_error("expected a string", self._data, len(self._data))
        var pos_ptr = self._positions.unsafe_ptr()
        var raw_pos = pos_ptr[unsafe_offset=self._pos_idx]
        var off = Int(raw_pos & POS_OFFSET_MASK)
        if self._data.unsafe_ptr()[unsafe_offset=off] != UInt8(ord('"')):
            raise parse_error("expected a string", self._data, off)
        var close_off = Int(pos_ptr[unsafe_offset=self._pos_idx + 1])
        var has_esc = (
            (raw_pos & POS_HAS_ESCAPE) != 0
        ) if self._has_escape_flags else _has_backslash(
            self._data, off + 1, close_off
        )
        if has_esc:
            raise parse_error(
                (
                    "string contains escapes; call as_string() instead of"
                    " string_span()"
                ),
                self._data,
                off + 1,
            )
        return StringSpan[Self.origin](
            unsafe_from_utf8=self._data[off + 1 : close_off]
        )

    @always_inline
    def as_string(self) raises -> String:
        """Validate and decode a JSON string, unescaping when needed."""
        self._check_stage1()
        if self._pos_idx < len(self._positions) and self._has_escape_flags:
            var pos_ptr = self._positions.unsafe_ptr()
            var raw_pos = pos_ptr[unsafe_offset=self._pos_idx]
            var off = Int(raw_pos & POS_OFFSET_MASK)
            if (
                self._data.unsafe_ptr()[unsafe_offset=off] == UInt8(ord('"'))
                and (raw_pos & POS_HAS_ESCAPE) == 0
            ):
                var close_off = Int(pos_ptr[unsafe_offset=self._pos_idx + 1])
                return String(unsafe_from_utf8=self._data[off + 1 : close_off])
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        return r.read_string()

    @always_inline
    def as_int(self) raises -> Int:
        self._check_stage1()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        return Int(r.read_int[DType.int64]())

    @always_inline
    def as_int64(self) raises -> Int64:
        self._check_stage1()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        return r.read_int[DType.int64]()

    @always_inline
    def as_uint(self) raises -> UInt64:
        self._check_stage1()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        return r.read_int[DType.uint64]()

    @always_inline
    def as_float(self) raises -> Float64:
        self._check_stage1()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        return r.read_float[DType.float64]()

    @always_inline
    def as_bool(self) raises -> Bool:
        self._check_stage1()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        return r.read_bool()

    @always_inline
    def expect_null(self) raises:
        self._check_stage1()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        r.read_null()

    def raw_json(self) raises -> Span[UInt8, Self.origin]:
        """Return this value's exact raw JSON byte slice.

        Containers and strings locate their closing delimiter via the Stage-1
        structural index (verifying balanced `{}` / `[]`); primitives are
        strictly validated via `JsonReader`.
        """
        self._check_stage1()
        if self._pos_idx >= len(self._positions):
            raise parse_error(
                "unexpected end of input", self._data, len(self._data)
            )
        var pos_ptr = self._positions.unsafe_ptr()
        var off = Int(pos_ptr[unsafe_offset=self._pos_idx] & POS_OFFSET_MASK)
        var c = self._data.unsafe_ptr()[unsafe_offset=off]
        if c == UInt8(ord('"')):
            var close_off = Int(pos_ptr[unsafe_offset=self._pos_idx + 1])
            return self._data[off : close_off + 1]
        if c == UInt8(ord("{")) or c == UInt8(ord("[")):
            var after_idx = _skip_indexed_container(
                self._data, self._positions, self._pos_idx, c
            )
            var end_off = (
                Int(pos_ptr[unsafe_offset=after_idx - 1] & POS_OFFSET_MASK) + 1
            )
            return self._data[off:end_off]
        var r = JsonReader[Self.origin](self._data)
        r.pos = off
        var span = r.skip_value()
        return self._data[span[0] : span[1]]

    def as_object(self) raises -> OnDemandObject[Self.origin, Self.idx_origin]:
        """Enter this JSON object without parsing its members."""
        self._check_stage1()
        if self._pos_idx >= len(self._positions):
            raise parse_error("expected '{'", self._data, len(self._data))
        var off = Int(
            self._positions.unsafe_ptr()[unsafe_offset=self._pos_idx]
            & POS_OFFSET_MASK
        )
        if self._data.unsafe_ptr()[unsafe_offset=off] != UInt8(ord("{")):
            raise parse_error("expected '{'", self._data, off)
        return OnDemandObject[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            self._pos_idx + 1,
            self._err_flags,
            self._has_escape_flags,
        )

    def as_array(self) raises -> OnDemandArray[Self.origin, Self.idx_origin]:
        """Enter this JSON array without parsing its elements."""
        self._check_stage1()
        if self._pos_idx >= len(self._positions):
            raise parse_error("expected '['", self._data, len(self._data))
        var off = Int(
            self._positions.unsafe_ptr()[unsafe_offset=self._pos_idx]
            & POS_OFFSET_MASK
        )
        if self._data.unsafe_ptr()[unsafe_offset=off] != UInt8(ord("[")):
            raise parse_error("expected '['", self._data, off)
        return OnDemandArray[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            self._pos_idx + 1,
            self._err_flags,
            self._has_escape_flags,
        )

    def find_field(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        """Find field `key` in this JSON object, skipping earlier members via
        the Stage-1 structural index."""
        self._check_stage1()
        if self._pos_idx >= len(self._positions):
            raise parse_error("expected '{'", self._data, len(self._data))
        var off = Int(
            self._positions.unsafe_ptr()[unsafe_offset=self._pos_idx]
            & POS_OFFSET_MASK
        )
        if self._data.unsafe_ptr()[unsafe_offset=off] != UInt8(ord("{")):
            raise parse_error("expected '{'", self._data, off)
        var wanted = key.as_bytes()
        var cur_idx = self._pos_idx + 1
        var first = True
        while _next_indexed_member(self._data, self._positions, cur_idx, first):
            first = False
            var k = _read_indexed_key(
                self._data,
                self._positions,
                cur_idx,
                self._has_escape_flags,
            )
            var val_idx = cur_idx
            if _key_matches_span(self._data, k, wanted):
                return OnDemandValue[Self.origin, Self.idx_origin](
                    self._data,
                    self._positions,
                    val_idx,
                    self._err_flags,
                    self._has_escape_flags,
                )
            cur_idx = _skip_indexed_value(self._data, self._positions, val_idx)
        raise parse_error(
            "field '" + String(key) + "' not found", self._data, off
        )

    @always_inline
    def find_field(
        self, key: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.find_field(key)

    @always_inline
    def __getitem__(
        self, key: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.find_field(StringSpan(key))

    def __getitem__(
        self, index: Int
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        var arr = self.as_array()
        return arr.at(index)

    def _step_pointer_token[
        strict: Bool
    ](self, token: String) raises -> Optional[
        OnDemandValue[Self.origin, Self.idx_origin]
    ]:
        self._check_stage1()
        if self._pos_idx >= len(self._positions):
            comptime if strict:
                raise parse_error(
                    "JSON Pointer token '" + token + "' hit end of input",
                    self._data,
                    len(self._data),
                )
            return None
        var off = Int(
            self._positions.unsafe_ptr()[unsafe_offset=self._pos_idx]
            & POS_OFFSET_MASK
        )
        var c = self._data.unsafe_ptr()[unsafe_offset=off]
        if c == UInt8(ord("{")):
            var wanted = token.as_bytes()
            var cur_idx = self._pos_idx + 1
            var first = True
            while _next_indexed_member(
                self._data, self._positions, cur_idx, first
            ):
                first = False
                var k = _read_indexed_key(
                    self._data,
                    self._positions,
                    cur_idx,
                    self._has_escape_flags,
                )
                var val_idx = cur_idx
                if _key_matches_span(self._data, k, wanted):
                    return OnDemandValue[Self.origin, Self.idx_origin](
                        self._data,
                        self._positions,
                        val_idx,
                        self._err_flags,
                        self._has_escape_flags,
                    )
                cur_idx = _skip_indexed_value(
                    self._data, self._positions, val_idx
                )
            comptime if strict:
                raise parse_error(
                    "JSON Pointer field '" + token + "' not found",
                    self._data,
                    off,
                )
            return None
        if c == UInt8(ord("[")):
            var idx: Int
            comptime if strict:
                idx = index_value(token)
            else:
                try:
                    idx = index_value(token)
                except:
                    return None
            var cur_idx = self._pos_idx + 1
            var first = True
            var cur = 0
            while _next_indexed_element(
                self._data, self._positions, cur_idx, first
            ):
                first = False
                if cur == idx:
                    return OnDemandValue[Self.origin, Self.idx_origin](
                        self._data,
                        self._positions,
                        cur_idx,
                        self._err_flags,
                        self._has_escape_flags,
                    )
                cur_idx = _skip_indexed_value(
                    self._data, self._positions, cur_idx
                )
                cur += 1
            comptime if strict:
                raise Error(
                    "JSON Pointer array index out of range: "
                    + token
                    + " (length "
                    + String(cur)
                    + ")"
                )
            return None
        comptime if strict:
            raise parse_error(
                "JSON Pointer cannot descend into scalar at token '"
                + token
                + "'",
                self._data,
                off,
            )
        return None

    def at(
        self, pointer: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        """Resolve an RFC 6901 JSON Pointer from this value without building a
        DOM tape."""
        var tokens = parse_pointer(pointer)
        var current = self
        for i in range(len(tokens)):
            current = current._step_pointer_token[True](tokens[i]).value()
        return current

    def try_at(
        self, pointer: String
    ) raises -> Optional[OnDemandValue[Self.origin, Self.idx_origin]]:
        """Resolve an RFC 6901 JSON Pointer, returning `None` if the target
        does not exist.

        Raises if `pointer` itself is malformed (missing leading `/` or
        invalid `~` escape) or if traversed JSON is malformed.
        """
        var tokens = parse_pointer(pointer)
        var current = self
        for i in range(len(tokens)):
            var nxt = current._step_pointer_token[False](tokens[i])
            if not nxt:
                return None
            current = nxt.value()
        return current

    def __iter__(
        self,
    ) raises -> OnDemandArrayIter[Self.origin, Self.idx_origin]:
        """Iterate elements of a JSON array directly (`for item in doc['items']:`).
        """
        var arr = self.as_array()
        return arr.__iter__()

    def decode[T: _Base](self) raises -> T:
        """Decode this value directly into a reflected Mojo type `T`.

        Bridges straight into `json.reflection._parse_into[T]` with zero
        intermediate `Document` tape or `Value` allocation.
        """
        self._check_stage1()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._byte_start()
        var slot = MaybeUninit[T]()
        try:
            _parse_into[T](r, Pointer(to=slot.unsafe_assume_init()))
        except e:
            slot^.unsafe_forget()
            raise e^
        return slot^.unsafe_assume_init()


struct OnDemandRef[origin: ImmOrigin, idx_origin: ImmOrigin](
    Copyable, ImplicitlyCopyable, Movable
):
    """Zero-allocation borrowed On-Demand document view backed by a caller-owned
    Stage-1 `StructuralIndex` (returned by `Parser.iterate`)."""

    var _data: Span[UInt8, Self.origin]
    var _positions: Span[UInt32, Self.idx_origin]
    var _err_flags: UInt8
    var _has_escape_flags: Bool

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        positions: Span[UInt32, Self.idx_origin],
        err_flags: UInt8,
        has_escape_flags: Bool,
    ):
        self._data = data
        self._positions = positions
        self._err_flags = err_flags
        self._has_escape_flags = has_escape_flags

    @always_inline
    def root(self) -> OnDemandValue[Self.origin, Self.idx_origin]:
        """Root `OnDemandValue` at the start of the document."""
        return OnDemandValue[Self.origin, Self.idx_origin](
            self._data,
            self._positions,
            0,
            self._err_flags,
            self._has_escape_flags,
        )

    def validate(self) raises:
        """Strictly validate the entire document (including unvisited subtrees
        and trailing content) against RFC 8259 without allocating a tape."""
        if self._err_flags != 0:
            _raise_stage1_error(self._data, self._err_flags)
        var r = JsonReader[Self.origin](self._data)
        _ = r.skip_value()
        r.expect_end()

    @always_inline
    def as_object(self) raises -> OnDemandObject[Self.origin, Self.idx_origin]:
        return self.root().as_object()

    @always_inline
    def as_array(self) raises -> OnDemandArray[Self.origin, Self.idx_origin]:
        return self.root().as_array()

    @always_inline
    def find_field(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.root().find_field(key)

    @always_inline
    def find_field(
        self, key: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.root().find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.root().find_field(key)

    @always_inline
    def __getitem__(
        self, key: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.root().find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        self, index: Int
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.root()[index]

    @always_inline
    def at(
        self, pointer: String
    ) raises -> OnDemandValue[Self.origin, Self.idx_origin]:
        return self.root().at(pointer)

    @always_inline
    def try_at(
        self, pointer: String
    ) raises -> Optional[OnDemandValue[Self.origin, Self.idx_origin]]:
        return self.root().try_at(pointer)

    @always_inline
    def __iter__(
        self,
    ) raises -> OnDemandArrayIter[Self.origin, Self.idx_origin]:
        return self.root().__iter__()

    @always_inline
    def string_span(self) raises -> StringSpan[Self.origin]:
        return self.root().string_span()

    @always_inline
    def as_string(self) raises -> String:
        return self.root().as_string()

    @always_inline
    def as_int(self) raises -> Int:
        return self.root().as_int()

    @always_inline
    def as_int64(self) raises -> Int64:
        return self.root().as_int64()

    @always_inline
    def as_uint(self) raises -> UInt64:
        return self.root().as_uint()

    @always_inline
    def as_float(self) raises -> Float64:
        return self.root().as_float()

    @always_inline
    def as_bool(self) raises -> Bool:
        return self.root().as_bool()

    @always_inline
    def is_null(self) -> Bool:
        return self.root().is_null()

    @always_inline
    def raw_json(self) raises -> Span[UInt8, Self.origin]:
        return self.root().raw_json()

    def decode[T: _Base](self) raises -> T:
        """Decode the root JSON value into a reflected type `T` and verify
        there is no trailing non-whitespace content."""
        if self._err_flags != 0:
            _raise_stage1_error(self._data, self._err_flags)
        var r = JsonReader[Self.origin](self._data)
        var slot = MaybeUninit[T]()
        try:
            _parse_into[T](r, Pointer(to=slot.unsafe_assume_init()))
        except e:
            slot^.unsafe_forget()
            raise e^
        try:
            r.expect_end()
        except e:
            slot^.unsafe_deinit()
            raise e^
        return slot^.unsafe_assume_init()


struct OnDemandDocument[origin: ImmOrigin](Copyable, Movable):
    """Stage-1 indexed On-Demand JSON document backed directly by input bytes.

    Construct via `on_demand(bytes)` or `on_demand(json_str)` (or reuse a
    `Parser` via `parser.iterate(bytes)` to avoid per-call index allocation).
    The backing buffer must remain alive while the document and any derived
    views or `StringSpan` slices are in use (enforced statically via `origin`).
    """

    var _data: Span[UInt8, Self.origin]
    var _index: StructuralIndex
    var _err_flags: UInt8

    def __init__(out self, data: Span[UInt8, Self.origin]):
        self._data = data
        self._index = parse_structural_simd_fused(data)
        self._err_flags = _stage1_err_flags(self._index)

    @always_inline
    def _ref(
        self,
    ) -> OnDemandRef[Self.origin, origin_of(self._index.positions)]:
        return OnDemandRef[Self.origin, origin_of(self._index.positions)](
            self._data,
            Span[UInt32, origin_of(self._index.positions)](
                unsafe_ptr=self._index.positions.unsafe_ptr().unsafe_origin_cast[
                    origin_of(self._index.positions)
                ](),
                length=len(self._index.positions),
            ),
            self._err_flags,
            self._index.has_escape_flags,
        )

    @always_inline
    def root(
        self,
    ) -> OnDemandValue[Self.origin, origin_of(self._index.positions)]:
        """Root `OnDemandValue` at the start of the document."""
        return self._ref().root()

    def validate(self) raises:
        """Strictly validate the entire document (including unvisited subtrees
        and trailing content) against RFC 8259 without allocating a tape."""
        self._ref().validate()

    @always_inline
    def as_object(
        self,
    ) raises -> OnDemandObject[Self.origin, origin_of(self._index.positions)]:
        return self._ref().as_object()

    @always_inline
    def as_array(
        self,
    ) raises -> OnDemandArray[Self.origin, origin_of(self._index.positions)]:
        return self._ref().as_array()

    @always_inline
    def find_field(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, origin_of(self._index.positions)]:
        return self._ref().find_field(key)

    @always_inline
    def find_field(
        self, key: String
    ) raises -> OnDemandValue[Self.origin, origin_of(self._index.positions)]:
        return self._ref().find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin, origin_of(self._index.positions)]:
        return self._ref().find_field(key)

    @always_inline
    def __getitem__(
        self, key: String
    ) raises -> OnDemandValue[Self.origin, origin_of(self._index.positions)]:
        return self._ref().find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        self, index: Int
    ) raises -> OnDemandValue[Self.origin, origin_of(self._index.positions)]:
        return self._ref()[index]

    @always_inline
    def at(
        self, pointer: String
    ) raises -> OnDemandValue[Self.origin, origin_of(self._index.positions)]:
        """Resolve an RFC 6901 JSON Pointer against the root value."""
        return self._ref().at(pointer)

    @always_inline
    def try_at(
        self, pointer: String
    ) raises -> Optional[
        OnDemandValue[Self.origin, origin_of(self._index.positions)]
    ]:
        """Resolve an RFC 6901 JSON Pointer, returning `None` when absent."""
        return self._ref().try_at(pointer)

    @always_inline
    def __iter__(
        self,
    ) raises -> OnDemandArrayIter[
        Self.origin, origin_of(self._index.positions)
    ]:
        return self._ref().__iter__()

    @always_inline
    def string_span(self) raises -> StringSpan[Self.origin]:
        return self._ref().string_span()

    @always_inline
    def as_string(self) raises -> String:
        return self._ref().as_string()

    @always_inline
    def as_int(self) raises -> Int:
        return self._ref().as_int()

    @always_inline
    def as_int64(self) raises -> Int64:
        return self._ref().as_int64()

    @always_inline
    def as_uint(self) raises -> UInt64:
        return self._ref().as_uint()

    @always_inline
    def as_float(self) raises -> Float64:
        return self._ref().as_float()

    @always_inline
    def as_bool(self) raises -> Bool:
        return self._ref().as_bool()

    @always_inline
    def is_null(self) -> Bool:
        return self._ref().is_null()

    @always_inline
    def raw_json(self) raises -> Span[UInt8, Self.origin]:
        return self._ref().raw_json()

    def decode[T: _Base](self) raises -> T:
        """Decode the root JSON value into a reflected type `T` and verify
        there is no trailing non-whitespace content."""
        return self._ref().decode[T]()


@always_inline
def on_demand[o: ImmOrigin](bytes: Span[UInt8, o]) -> OnDemandDocument[o]:
    """Create a Stage-1 indexed `OnDemandDocument` over raw JSON UTF-8 bytes."""
    return OnDemandDocument[o](bytes)


@always_inline
def on_demand[o: ImmOrigin](ref[o] s: String) -> OnDemandDocument[o]:
    """Create a Stage-1 indexed `OnDemandDocument` borrowing a `String`."""
    return OnDemandDocument[o](
        Span[UInt8, o](
            unsafe_ptr=s.unsafe_ptr().unsafe_origin_cast[o](),
            length=s.byte_length(),
        )
    )


@always_inline
def on_demand[o: ImmOrigin](s: StringSpan[o]) -> OnDemandDocument[o]:
    """Create a Stage-1 indexed `OnDemandDocument` borrowing a `StringSpan`."""
    return OnDemandDocument[o](s.as_bytes())


struct OnDemandNDJSONIter[origin: ImmOrigin](Copyable, Iterator, Movable):
    """Zero-copy iterator over newline-delimited JSON (NDJSON).

    Yields one `OnDemandDocument[origin]` slice per non-empty,
    non-whitespace-only line without allocating line strings or building
    DOM tapes.
    """

    comptime Element = OnDemandDocument[Self.origin]

    var _data: Span[UInt8, Self.origin]
    var _pos: Int

    @always_inline
    def __init__(out self, data: Span[UInt8, Self.origin]):
        self._data = data
        self._pos = 0

    @always_inline
    def __iter__(self) -> Self:
        return self.copy()

    def _next_line_bounds(self) -> Tuple[Int, Int, Int]:
        """Return `(line_start, line_end, next_pos)` for the next non-blank
        line, or `(-1, -1, n)` when exhausted."""
        var n = len(self._data)
        var ptr = self._data.unsafe_ptr()
        var i = self._pos
        while i < n:
            var line_start = i
            while i < n and ptr[unsafe_offset=i] != UInt8(0x0A):
                i += 1
            var line_end = i
            var next_pos = i + 1 if i < n else n
            if line_end > line_start and ptr[
                unsafe_offset=line_end - 1
            ] == UInt8(0x0D):
                line_end -= 1
            var j = line_start
            while j < line_end and is_ws(ptr[unsafe_offset=j]):
                j += 1
            if j < line_end:
                return (line_start, line_end, next_pos)
            i = next_pos
        return (-1, -1, n)

    @always_inline
    def __has_next__(self) -> Bool:
        return self._next_line_bounds()[0] >= 0

    def __next__(
        mut self,
    ) raises StopIteration -> OnDemandDocument[Self.origin]:
        var b = self._next_line_bounds()
        self._pos = b[2]
        if b[0] < 0:
            raise StopIteration()
        return OnDemandDocument[Self.origin](self._data[b[0] : b[1]])


@always_inline
def on_demand_ndjson[
    o: ImmOrigin
](bytes: Span[UInt8, o]) -> OnDemandNDJSONIter[o]:
    """Create a zero-copy NDJSON iterator over raw UTF-8 bytes."""
    return OnDemandNDJSONIter[o](bytes)


@always_inline
def on_demand_ndjson[o: ImmOrigin](ref[o] s: String) -> OnDemandNDJSONIter[o]:
    """Create a zero-copy NDJSON iterator borrowing a `String`."""
    return OnDemandNDJSONIter[o](
        Span[UInt8, o](
            unsafe_ptr=s.unsafe_ptr().unsafe_origin_cast[o](),
            length=s.byte_length(),
        )
    )


@always_inline
def on_demand_ndjson[o: ImmOrigin](s: StringSpan[o]) -> OnDemandNDJSONIter[o]:
    """Create a zero-copy NDJSON iterator borrowing a `StringSpan`."""
    return OnDemandNDJSONIter[o](s.as_bytes())
