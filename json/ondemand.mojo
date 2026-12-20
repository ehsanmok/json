"""High-level zero-copy On-Demand JSON API.

`OnDemandDocument`, `OnDemandValue`, `OnDemandObject`, and `OnDemandArray`
navigate JSON bytes directly in place without allocating a `Document` tape,
string pools, or `ArcPointer` refcounts.

Unwanted containers are skipped using the 64-byte SIMD CLMUL structural
walker in `JsonReader.skip_value` with full RFC 8259 validation. Clean
strings are returned as zero-copy `StringSpan[origin]` slices directly
into the input buffer, and any sub-value can be decoded straight into a
typed Mojo struct via `.decode[MyStruct]()`.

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

from .cpu.validate import is_ws
from .errors import parse_error
from .pointer import index_value, parse_pointer
from .reader import JsonReader, KeySpan
from .reflection import _Base, _parse_into
from .unicode import unescape_json_string_span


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


struct OnDemandField[origin: ImmOrigin](Copyable, ImplicitlyCopyable, Movable):
    """One `(key, value)` member yielded while iterating an `OnDemandObject`."""

    var _data: Span[UInt8, Self.origin]
    var _key: KeySpan
    var _val_start: Int

    @always_inline
    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        key: KeySpan,
        val_start: Int,
    ):
        self._data = data
        self._key = key
        self._val_start = val_start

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
    def value(self) -> OnDemandValue[Self.origin]:
        """Borrowed `OnDemandValue` positioned at this member's value."""
        return OnDemandValue[Self.origin](self._data, self._val_start)


struct OnDemandArrayIter[origin: ImmOrigin](Copyable, Iterator, Movable):
    """Forward O(N) iterator over an `OnDemandArray`'s elements.

    Yields each element as a zero-copy `OnDemandValue[origin]` and skips
    across each element with SIMD structural validation on the next step.
    """

    comptime Element = OnDemandValue[Self.origin]

    var _data: Span[UInt8, Self.origin]
    var _pos: Int
    var _first: Bool
    var _done: Bool

    @always_inline
    def __init__(out self, data: Span[UInt8, Self.origin], after_lbracket: Int):
        self._data = data
        self._pos = after_lbracket
        self._first = True
        self._done = False

    @always_inline
    def __iter__(self) -> Self:
        return self.copy()

    @always_inline
    def __has_next__(self) -> Bool:
        return not self._done

    def __next__(mut self) raises StopIteration -> OnDemandValue[Self.origin]:
        if self._done:
            raise StopIteration()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._pos
        r.depth = 1
        try:
            if not r.next_element(self._first):
                self._pos = r.pos
                self._done = True
                raise StopIteration()
            self._first = False
            r.skip_ws()
            var elem_start = r.pos
            _ = r.skip_value()
            self._pos = r.pos
            return OnDemandValue[Self.origin](self._data, elem_start)
        except StopIteration:
            raise StopIteration()
        except:
            self._done = True
            raise StopIteration()


struct OnDemandArray[origin: ImmOrigin](Copyable, Movable):
    """Zero-copy forward view over a JSON array.

    Supports both `for item in arr:` iteration and raising `next_value()`
    iteration (which propagates RFC 8259 parse errors).
    """

    var _data: Span[UInt8, Self.origin]
    var _start: Int
    var _pos: Int
    var _first: Bool
    var _done: Bool

    @always_inline
    def __init__(out self, data: Span[UInt8, Self.origin], after_lbracket: Int):
        self._data = data
        self._start = after_lbracket
        self._pos = after_lbracket
        self._first = True
        self._done = False

    @always_inline
    def reset(mut self):
        """Rewind cursor back to the first array element."""
        self._pos = self._start
        self._first = True
        self._done = False

    @always_inline
    def __iter__(self) -> OnDemandArrayIter[Self.origin]:
        return OnDemandArrayIter[Self.origin](self._data, self._start)

    def next_value(mut self) raises -> Optional[OnDemandValue[Self.origin]]:
        """Advance to the next element, raising on malformed JSON.

        Returns `None` when the closing `]` is reached.
        """
        if self._done:
            return None
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._pos
        r.depth = 1
        if not r.next_element(self._first):
            self._pos = r.pos
            self._done = True
            return None
        self._first = False
        r.skip_ws()
        var elem_start = r.pos
        _ = r.skip_value()
        self._pos = r.pos
        return OnDemandValue[Self.origin](self._data, elem_start)

    def at(self, index: Int) raises -> OnDemandValue[Self.origin]:
        """Return the element at `index`, validating and skipping earlier ones.
        """
        if index < 0:
            raise parse_error("negative array index", self._data, self._start)
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        r.depth = 1
        var first = True
        var idx = 0
        while r.next_element(first):
            first = False
            if idx == index:
                r.skip_ws()
                return OnDemandValue[Self.origin](self._data, r.pos)
            _ = r.skip_value()
            idx += 1
        raise parse_error(
            "array index " + String(index) + " out of range",
            self._data,
            self._start,
        )

    @always_inline
    def __getitem__(self, index: Int) raises -> OnDemandValue[Self.origin]:
        return self.at(index)


struct OnDemandObjectIter[origin: ImmOrigin](Copyable, Iterator, Movable):
    """Forward O(N) iterator over an `OnDemandObject`'s `(key, value)` members.
    """

    comptime Element = OnDemandField[Self.origin]

    var _data: Span[UInt8, Self.origin]
    var _pos: Int
    var _first: Bool
    var _done: Bool

    @always_inline
    def __init__(out self, data: Span[UInt8, Self.origin], after_lbrace: Int):
        self._data = data
        self._pos = after_lbrace
        self._first = True
        self._done = False

    @always_inline
    def __iter__(self) -> Self:
        return self.copy()

    @always_inline
    def __has_next__(self) -> Bool:
        return not self._done

    def __next__(mut self) raises StopIteration -> OnDemandField[Self.origin]:
        if self._done:
            raise StopIteration()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._pos
        r.depth = 1
        try:
            if not r.next_member(self._first):
                self._pos = r.pos
                self._done = True
                raise StopIteration()
            self._first = False
            var key = r.read_key()
            r.skip_ws()
            var val_start = r.pos
            _ = r.skip_value()
            self._pos = r.pos
            return OnDemandField[Self.origin](self._data, key, val_start)
        except StopIteration:
            raise StopIteration()
        except:
            self._done = True
            raise StopIteration()


struct OnDemandObject[origin: ImmOrigin](Copyable, Movable):
    """Zero-copy cursor over a JSON object.

    `find_field(name)` scans forward from the current cursor position (making
    in-order field lookups O(1) without rescanning earlier fields) and wraps
    around once from the object start if the requested field appeared earlier.
    """

    var _data: Span[UInt8, Self.origin]
    var _start: Int
    var _pos: Int
    var _first: Bool

    @always_inline
    def __init__(out self, data: Span[UInt8, Self.origin], after_lbrace: Int):
        self._data = data
        self._start = after_lbrace
        self._pos = after_lbrace
        self._first = True

    @always_inline
    def reset(mut self):
        """Rewind cursor back to the first object member."""
        self._pos = self._start
        self._first = True

    @always_inline
    def __iter__(self) -> OnDemandObjectIter[Self.origin]:
        return OnDemandObjectIter[Self.origin](self._data, self._start)

    @always_inline
    def items(self) -> OnDemandObjectIter[Self.origin]:
        """Iterate `(key, value)` fields in document order."""
        return OnDemandObjectIter[Self.origin](self._data, self._start)

    def next_field(mut self) raises -> Optional[OnDemandField[Self.origin]]:
        """Advance to the next member, raising on malformed JSON.

        Returns `None` when the closing `}` is reached.
        """
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._pos
        r.depth = 1
        if not r.next_member(self._first):
            self._pos = r.pos
            return None
        self._first = False
        var key = r.read_key()
        r.skip_ws()
        var val_start = r.pos
        _ = r.skip_value()
        self._pos = r.pos
        return OnDemandField[Self.origin](self._data, key, val_start)

    def find_field(
        mut self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin]:
        """Find a member by name, scanning forward first and wrapping once."""
        var wanted = key.as_bytes()
        var start_pos = self._pos
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._pos
        r.depth = 1
        var first = self._first
        while r.next_member(first):
            first = False
            var k = r.read_key()
            r.skip_ws()
            var val_start = r.pos
            if _key_matches_span(self._data, k, wanted):
                _ = r.skip_value()
                self._pos = r.pos
                self._first = False
                return OnDemandValue[Self.origin](self._data, val_start)
            _ = r.skip_value()

        # Wrap around once if we started past the beginning of the object.
        if start_pos != self._start:
            r.pos = self._start
            r.depth = 1
            first = True
            while r.pos < start_pos and r.next_member(first):
                first = False
                var k = r.read_key()
                r.skip_ws()
                var val_start = r.pos
                if _key_matches_span(self._data, k, wanted):
                    _ = r.skip_value()
                    self._pos = r.pos
                    self._first = False
                    return OnDemandValue[Self.origin](self._data, val_start)
                _ = r.skip_value()

        raise parse_error(
            "field '" + String(key) + "' not found", self._data, self._start
        )

    @always_inline
    def find_field(mut self, key: String) raises -> OnDemandValue[Self.origin]:
        return self.find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        mut self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin]:
        return self.find_field(key)

    @always_inline
    def __getitem__(mut self, key: String) raises -> OnDemandValue[Self.origin]:
        return self.find_field(StringSpan(key))


struct OnDemandValue[origin: ImmOrigin](Copyable, ImplicitlyCopyable, Movable):
    """Lightweight 24-byte zero-copy handle positioned at a JSON value.

    Nothing is parsed until an accessor is called. Clean strings return a
    `StringSpan[origin]` slice directly into the input buffer, containers
    can be navigated or iterated lazily, and any value can be decoded
    directly into a reflected struct via `.decode[T]()`.
    """

    var _data: Span[UInt8, Self.origin]
    var _start: Int

    @always_inline
    def __init__(out self, data: Span[UInt8, Self.origin], start: Int):
        self._data = data
        self._start = start

    @always_inline
    def _first_byte(self) -> UInt8:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        return r.peek()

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
        """Validate and return a zero-copy `StringSpan` for a clean JSON string.

        Raises if the value is not a string, is malformed, or contains
        backslash escapes (call `as_string()` when escapes may be present).
        """
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        if r.peek() != UInt8(ord('"')):
            raise r.error("expected a string")
        var bounds = r.read_string_bounds()
        if bounds[2]:
            raise parse_error(
                (
                    "string contains escapes; call as_string() instead of"
                    " string_span()"
                ),
                self._data,
                bounds[0],
            )
        return StringSpan[Self.origin](
            unsafe_from_utf8=self._data[bounds[0] : bounds[1]]
        )

    @always_inline
    def as_string(self) raises -> String:
        """Validate and decode a JSON string, unescaping when needed."""
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        return r.read_string()

    @always_inline
    def as_int(self) raises -> Int:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        return Int(r.read_int[DType.int64]())

    @always_inline
    def as_int64(self) raises -> Int64:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        return r.read_int[DType.int64]()

    @always_inline
    def as_uint(self) raises -> UInt64:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        return r.read_int[DType.uint64]()

    @always_inline
    def as_float(self) raises -> Float64:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        return r.read_float[DType.float64]()

    @always_inline
    def as_bool(self) raises -> Bool:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        return r.read_bool()

    @always_inline
    def expect_null(self) raises:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        r.read_null()

    def raw_json(self) raises -> Span[UInt8, Self.origin]:
        """Validate this value (including any nested containers via SIMD)
        and return its exact raw JSON byte slice."""
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        var span = r.skip_value()
        return self._data[span[0] : span[1]]

    def as_object(self) raises -> OnDemandObject[Self.origin]:
        """Enter this JSON object without parsing its members."""
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        r.expect_object_begin()
        return OnDemandObject[Self.origin](self._data, r.pos)

    def as_array(self) raises -> OnDemandArray[Self.origin]:
        """Enter this JSON array without parsing its elements."""
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        r.expect_array_begin()
        return OnDemandArray[Self.origin](self._data, r.pos)

    def find_field(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin]:
        """Find field `key` in this JSON object, skipping earlier members with
        SIMD validation."""
        var wanted = key.as_bytes()
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        r.expect_object_begin()
        var first = True
        while r.next_member(first):
            first = False
            var k = r.read_key()
            r.skip_ws()
            var val_start = r.pos
            if _key_matches_span(self._data, k, wanted):
                return OnDemandValue[Self.origin](self._data, val_start)
            _ = r.skip_value()
        raise parse_error(
            "field '" + String(key) + "' not found", self._data, self._start
        )

    @always_inline
    def find_field(self, key: String) raises -> OnDemandValue[Self.origin]:
        return self.find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin]:
        return self.find_field(key)

    @always_inline
    def __getitem__(self, key: String) raises -> OnDemandValue[Self.origin]:
        return self.find_field(StringSpan(key))

    def __getitem__(self, index: Int) raises -> OnDemandValue[Self.origin]:
        var arr = self.as_array()
        return arr.at(index)

    def _step_pointer_token[
        strict: Bool
    ](self, token: String) raises -> Optional[OnDemandValue[Self.origin]]:
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        r.skip_ws()
        if r.pos >= len(self._data):
            comptime if strict:
                raise parse_error(
                    "JSON Pointer token '" + token + "' hit end of input",
                    self._data,
                    r.pos,
                )
            return None
        var c = self._data[r.pos]
        if c == UInt8(ord("{")):
            r.expect_object_begin()
            var wanted = token.as_bytes()
            var first = True
            while r.next_member(first):
                first = False
                var k = r.read_key()
                r.skip_ws()
                var val_start = r.pos
                if _key_matches_span(self._data, k, wanted):
                    return OnDemandValue[Self.origin](self._data, val_start)
                _ = r.skip_value()
            comptime if strict:
                raise parse_error(
                    "JSON Pointer field '" + token + "' not found",
                    self._data,
                    self._start,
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
            r.expect_array_begin()
            var first = True
            var cur = 0
            while r.next_element(first):
                first = False
                r.skip_ws()
                var elem_start = r.pos
                if cur == idx:
                    return OnDemandValue[Self.origin](self._data, elem_start)
                _ = r.skip_value()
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
                r.pos,
            )
        return None

    def at(self, pointer: String) raises -> OnDemandValue[Self.origin]:
        """Resolve an RFC 6901 JSON Pointer from this value without building a
        DOM tape."""
        var tokens = parse_pointer(pointer)
        var current = self
        for i in range(len(tokens)):
            current = current._step_pointer_token[True](tokens[i]).value()
        return current

    def try_at(
        self, pointer: String
    ) raises -> Optional[OnDemandValue[Self.origin]]:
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

    def __iter__(self) raises -> OnDemandArrayIter[Self.origin]:
        """Iterate elements of a JSON array directly (`for item in doc['items']:`).
        """
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        r.expect_array_begin()
        return OnDemandArrayIter[Self.origin](self._data, r.pos)

    def decode[T: _Base](self) raises -> T:
        """Decode this value directly into a reflected Mojo type `T`.

        Bridges straight into `json.reflection._parse_into[T]` with zero
        intermediate `Document` tape or `Value` allocation.
        """
        var r = JsonReader[Self.origin](self._data)
        r.pos = self._start
        var slot = MaybeUninit[T]()
        try:
            _parse_into[T](r, Pointer(to=slot.unsafe_assume_init()))
        except e:
            slot^.unsafe_forget()
            raise e^
        return slot^.unsafe_assume_init()


struct OnDemandDocument[origin: ImmOrigin](
    Copyable, ImplicitlyCopyable, Movable
):
    """Zero-allocation On-Demand JSON document backed directly by input bytes.

    Construct via `on_demand(bytes)` or `on_demand(json_str)`. The backing
    buffer must remain alive while the document and any derived views or
    `StringSpan` slices are in use (enforced statically via `origin`).
    """

    var _data: Span[UInt8, Self.origin]

    @always_inline
    def __init__(out self, data: Span[UInt8, Self.origin]):
        self._data = data

    @always_inline
    def root(self) -> OnDemandValue[Self.origin]:
        """Root `OnDemandValue` at the start of the document."""
        return OnDemandValue[Self.origin](self._data, 0)

    def validate(self) raises:
        """Validate the entire document (including trailing content) against
        RFC 8259 using the 64-byte SIMD skipper without allocating a tape."""
        var r = JsonReader[Self.origin](self._data)
        _ = r.skip_value()
        r.expect_end()

    @always_inline
    def as_object(self) raises -> OnDemandObject[Self.origin]:
        return self.root().as_object()

    @always_inline
    def as_array(self) raises -> OnDemandArray[Self.origin]:
        return self.root().as_array()

    @always_inline
    def find_field(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin]:
        return self.root().find_field(key)

    @always_inline
    def find_field(self, key: String) raises -> OnDemandValue[Self.origin]:
        return self.root().find_field(StringSpan(key))

    @always_inline
    def __getitem__(
        self, key: StringSpan[_]
    ) raises -> OnDemandValue[Self.origin]:
        return self.root().find_field(key)

    @always_inline
    def __getitem__(self, key: String) raises -> OnDemandValue[Self.origin]:
        return self.root().find_field(StringSpan(key))

    @always_inline
    def __getitem__(self, index: Int) raises -> OnDemandValue[Self.origin]:
        return self.root()[index]

    @always_inline
    def at(self, pointer: String) raises -> OnDemandValue[Self.origin]:
        """Resolve an RFC 6901 JSON Pointer against the root value."""
        return self.root().at(pointer)

    @always_inline
    def try_at(
        self, pointer: String
    ) raises -> Optional[OnDemandValue[Self.origin]]:
        """Resolve an RFC 6901 JSON Pointer, returning `None` when absent."""
        return self.root().try_at(pointer)

    @always_inline
    def __iter__(self) raises -> OnDemandArrayIter[Self.origin]:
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


@always_inline
def on_demand[o: ImmOrigin](bytes: Span[UInt8, o]) -> OnDemandDocument[o]:
    """Create a zero-copy `OnDemandDocument` over raw JSON UTF-8 bytes."""
    return OnDemandDocument[o](bytes)


@always_inline
def on_demand[o: ImmOrigin](ref[o] s: String) -> OnDemandDocument[o]:
    """Create a zero-copy `OnDemandDocument` borrowing a `String`."""
    return OnDemandDocument[o](
        Span[UInt8, o](
            unsafe_ptr=s.unsafe_ptr().unsafe_origin_cast[o](),
            length=s.byte_length(),
        )
    )


@always_inline
def on_demand[o: ImmOrigin](s: StringSpan[o]) -> OnDemandDocument[o]:
    """Create a zero-copy `OnDemandDocument` borrowing a `StringSpan`."""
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
