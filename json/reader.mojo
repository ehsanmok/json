# A byte cursor for reading JSON straight into typed values.
#
# The typed read path used to go `loads` -> tape `Document` -> `Value`
# walk -> struct. That builds a whole document representation, with its
# own allocations and refcounts, only to throw it away one field later:
# a hundred records cost a tape, a string pool, an atomic increment per
# field access, and a `String` allocation per object key merely to
# compare it. And it could not build a `List[<struct>]` at all.
#
# This reads forward through the bytes and writes each value into its
# final home. No tape, no `Value`, no intermediate anything. It is used
# by `deserialize_json`; `loads` still exists and still produces a
# `Document`, because a caller who wants to navigate a document rather
# than decode it into known types needs exactly that.
#
# Validation is not relaxed for speed. The reader calls the same
# `scan_number` and the same string validators stage 2 does, so a
# document the tape parser rejects is rejected here, byte for byte,
# with the same message.

from std.bit import count_trailing_zeros
from std.collections import List
from std.memory.unsafe import bitcast, pack_bits
from std.sys import simd_byte_width

from .cpu.number_parse import (
    NUM_ERR_LEADING_ZERO,
    NUM_FLOAT,
    NUM_INVALID,
    NUM_UINT,
    parse_float_span,
    parse_int_checked,
    scan_number,
)
from .cpu.simd_clmul import find_escape_mask64, prefix_xor64
from .cpu.stage1 import classify_chunk, utf8_check_64_state
from .cpu.validate import (
    ESC_BAD_CHAR,
    ESC_LONE_SURROGATE,
    ESC_OK,
    ESC_TRAILING_BACKSLASH,
    STR_CONTROL,
    STR_ESCAPE,
    STR_NON_ASCII,
    find_control_char,
    first_invalid_utf8,
    is_valid_utf8,
    is_ws,
    skip_ws,
    validate_escapes,
)
from .errors import parse_error
from .unicode import unescape_json_string_span
from .writer import JsonWriter

comptime _QUOTE = UInt8(0x22)
comptime _BACKSLASH = UInt8(0x5C)
comptime _SPACE = UInt8(0x20)
comptime _BLOCK: Int = simd_byte_width()
"""One native SIMD register, so a chunk costs one instruction."""
comptime _MASK = _mask_dtype()
"""An unsigned integer wide enough to hold one bit per byte of a block."""


def _mask_dtype() -> DType:
    """One bit per byte of a SIMD block, as an integer type."""
    comptime assert (
        _BLOCK == 16 or _BLOCK == 32 or _BLOCK == 64
    ), "unsupported simd_byte_width()"
    comptime if _BLOCK == 16:
        return DType.uint16
    elif _BLOCK == 32:
        return DType.uint32
    else:
        return DType.uint64


comptime DEFAULT_MAX_DEPTH = 1024
"""Nesting past this is refused. Deep input is otherwise a stack hazard."""


@always_inline
def _narrow[
    dtype: DType
](magnitude: UInt64, negative: Bool) raises -> Scalar[dtype]:
    """Fit an already-validated magnitude into `dtype`, or raise.

    The wording matches `parse_int_checked`, because which of the two
    paths read the number is not something a caller should be able to
    tell from the error.
    """
    comptime if dtype.is_signed():
        if negative:
            if magnitude > UInt64(Scalar[dtype].max_finite) + 1:
                raise Error("integer out of range for " + String(dtype))
            if magnitude == UInt64(Scalar[dtype].max_finite) + 1:
                return Scalar[dtype].min_finite
            return -Scalar[dtype](magnitude)
        if magnitude > UInt64(Scalar[dtype].max_finite):
            raise Error("integer out of range for " + String(dtype))
        return Scalar[dtype](magnitude)
    else:
        if negative:
            raise Error("negative integer in an unsigned field")
        if magnitude > UInt64(Scalar[dtype].max_finite):
            raise Error("integer out of range for " + String(dtype))
        return Scalar[dtype](magnitude)


@fieldwise_init
struct KeySpan(ImplicitlyCopyable):
    """Where an object key's bytes are, and whether they need expanding."""

    var start: Int
    var end: Int
    var escaped: Bool


struct JsonReader[origin: ImmOrigin](Movable):
    """A forward cursor over JSON bytes.

    Borrows its input rather than owning it, so decoding a document
    does not begin by copying it.
    """

    var data: Span[UInt8, Self.origin]
    var pos: Int
    var depth: Int
    var max_depth: Int
    var strict_surrogates: Bool
    var scratch: List[UInt8]
    """Reused buffer for keys and strings that contain escapes."""

    def __init__(
        out self,
        data: Span[UInt8, Self.origin],
        *,
        max_depth: Int = DEFAULT_MAX_DEPTH,
        strict_surrogates: Bool = False,
    ):
        self.data = data
        self.pos = 0
        self.depth = 0
        self.max_depth = max_depth
        self.strict_surrogates = strict_surrogates
        self.scratch = List[UInt8]()
        # RFC 8259 section 8.1 allows a reader to ignore a byte order
        # mark, and enough producers emit one that refusing is not
        # useful behaviour.
        if (
            len(data) >= 3
            and data[0] == UInt8(0xEF)
            and data[1] == UInt8(0xBB)
            and data[2] == UInt8(0xBF)
        ):
            self.pos = 3

    # --- position ----------------------------------------------------

    def error(self, message: String) -> Error:
        """A located error at the cursor."""
        return parse_error(message, self.data, min(self.pos, len(self.data)))

    def error_at(self, message: String, at: Int) -> Error:
        return parse_error(message, self.data, at)

    @always_inline
    def skip_ws(mut self):
        """Advance past whitespace.

        A hand-written inline check for "the next byte is not
        whitespace" before this call was measured and was slower on
        every shape: the shared scan already opens with a scalar
        prelude for exactly that case, and the extra branch only
        added work.
        """
        self.pos = skip_ws(self.data, self.pos, len(self.data))

    @always_inline
    def peek(mut self) -> UInt8:
        """The next significant byte, or 0 at end of input.

        Zero is safe as the end marker: a NUL outside a string is not
        in the grammar, so every caller that compares against a real
        byte rejects it anyway.
        """
        self.skip_ws()
        if self.pos >= len(self.data):
            return 0
        return self.data[self.pos]

    def at_end(mut self) -> Bool:
        self.skip_ws()
        return self.pos >= len(self.data)

    def expect_end(mut self) raises:
        """Nothing but whitespace may follow the top-level value."""
        if not self.at_end():
            raise self.error("trailing content after top-level value")

    # --- containers --------------------------------------------------

    def _enter(mut self) raises:
        self.depth += 1
        if self.depth > self.max_depth:
            raise self.error("nesting depth exceeds " + String(self.max_depth))

    @always_inline
    def expect_object_begin(mut self) raises:
        if self.peek() != UInt8(ord("{")):
            raise self.error("expected '{'")
        self.pos += 1
        self._enter()

    @always_inline
    def expect_array_begin(mut self) raises:
        if self.peek() != UInt8(ord("[")):
            raise self.error("expected '['")
        self.pos += 1
        self._enter()

    @always_inline
    def next_member(mut self, first: Bool) raises -> Bool:
        """Advance to the next object member. False at the closing brace.

        Each byte is looked at once. The previous shape called `peek`
        three times per member, and every call re-ran the whitespace
        scan from a position where nothing had been consumed since the
        last one; the byte it returned was already in a register.
        """
        var c = self.peek()
        if c == UInt8(ord("}")):
            self.pos += 1
            self.depth -= 1
            return False
        if not first:
            if c != UInt8(ord(",")):
                raise self.error("expected ',' or '}' in object")
            self.pos += 1
            c = self.peek()
            if c == UInt8(ord("}")):
                raise self.error("trailing comma in object")
        if c != _QUOTE:
            raise self.error("expected string key")
        return True

    @always_inline
    def next_element(mut self, first: Bool) raises -> Bool:
        """Advance to the next array element. False at the closing bracket."""
        var c = self.peek()
        if c == UInt8(ord("]")):
            self.pos += 1
            self.depth -= 1
            return False
        if not first:
            if c != UInt8(ord(",")):
                raise self.error("expected ',' or ']' in array")
            self.pos += 1
            c = self.peek()
            if c == UInt8(ord("]")):
                raise self.error("trailing comma in array")
        # `peek` reports 0 both for a NUL byte and for end of input; only
        # the second is an unterminated array, and a NUL here would be
        # rejected as an unexpected character by whatever reads next.
        if c == 0 and self.pos >= len(self.data):
            raise self.error("unterminated array")
        return True

    # --- strings -----------------------------------------------------

    @always_inline
    def _scan_string(self, start: Int) -> Tuple[Int, UInt8]:
        """Find the closing quote and classify the body in one pass.

        Returns the offset of the quote that ends the string, or -1 if
        there is none, together with the `STR_*` flags describing what
        the body holds.

        Starts with a 16-byte SSE/NEON probe that resolves short keys
        and strings (< 16 bytes) without touching wider registers,
        using one signed-byte compare (`bitcast[int8] < 0x20`) to test
        both control bytes (`< 0x20`) and non-ASCII (`>= 0x80`) in a
        single instruction. Longer or escaped strings fall through to
        the native `_BLOCK`-wide SIMD loop.
        """
        var ptr = self.data.unsafe_ptr()
        var n = len(self.data)
        if start + 16 <= n:
            var chunk16 = ptr.unsafe_load[width=16, alignment=1](start)
            var hit16 = pack_bits[dtype=DType.uint16](
                chunk16.eq(_QUOTE) | chunk16.eq(_BACKSLASH)
            )
            if hit16 != 0:
                var off = Int(count_trailing_zeros(hit16))
                var at = start + off
                if ptr[unsafe_offset=at] == _QUOTE:
                    var before = (UInt16(1) << UInt16(off)) - 1
                    var bad = pack_bits[dtype=DType.uint16](
                        bitcast[DType.int8, 16](chunk16).lt(Int8(0x20))
                    )
                    if (bad & before) == 0:
                        return (at, 0)
                    var ctl = pack_bits[dtype=DType.uint16](chunk16.lt(_SPACE))
                    var non = pack_bits[dtype=DType.uint16](
                        chunk16.ge(UInt8(0x80))
                    )
                    var f: UInt8 = 0
                    if (ctl & before) != 0:
                        f |= STR_CONTROL
                    if (non & before) != 0:
                        f |= STR_NON_ASCII
                    return (at, f)
        return self._scan_string_long(start)

    @no_inline
    def _scan_string_long(self, start: Int) -> Tuple[Int, UInt8]:
        """Full native-width SIMD string scanner for strings >= 16 bytes,
        strings with escapes, or strings near the end of the buffer."""
        var ptr = self.data.unsafe_ptr()
        var n = len(self.data)
        var i = start
        var flags: UInt8 = 0
        var stop = n - _BLOCK

        while i <= stop:
            var chunk = ptr.unsafe_load[width=_BLOCK](i)
            var hit = pack_bits[dtype=_MASK](
                chunk.eq(_QUOTE) | chunk.eq(_BACKSLASH)
            )
            var ctl = pack_bits[dtype=_MASK](chunk.lt(_SPACE))
            var non = pack_bits[dtype=_MASK](chunk.ge(UInt8(0x80)))
            if hit == 0:
                if ctl != 0:
                    flags |= STR_CONTROL
                if non != 0:
                    flags |= STR_NON_ASCII
                i += _BLOCK
                continue
            var off = Int(count_trailing_zeros(hit))
            var before = (Scalar[_MASK](1) << Scalar[_MASK](off)) - 1
            if (ctl & before) != 0:
                flags |= STR_CONTROL
            if (non & before) != 0:
                flags |= STR_NON_ASCII
            var at = i + off
            if ptr[unsafe_offset=at] == _QUOTE:
                return (at, flags)
            flags |= STR_ESCAPE
            i = at + 2

        while i < n:
            var c = ptr[unsafe_offset=i]
            if c == _QUOTE:
                return (i, flags)
            if c == _BACKSLASH:
                flags |= STR_ESCAPE
                i += 2
                continue
            if c < _SPACE:
                flags |= STR_CONTROL
            elif c >= UInt8(0x80):
                flags |= STR_NON_ASCII
            i += 1
        return (-1, flags)

    @always_inline
    def _string_bounds(mut self) raises -> Tuple[Int, Int, UInt8]:
        """Consume a string literal; return its body and scan flags."""
        if self.peek() != _QUOTE:
            raise self.error("expected a string")
        return self._string_bounds_at_quote()

    @no_inline
    def _validate_string_flags(self, start: Int, end: Int, flags: UInt8) raises:
        """Cold-path validation for strings with control, non-ASCII, or escape flags.
        """
        if flags & STR_CONTROL != 0:
            var at = find_control_char(self.data, start, end)
            raise self.error_at("control character in string", at)
        if flags & STR_NON_ASCII != 0:
            if not is_valid_utf8(self.data[start:end]):
                raise self.error_at(
                    "invalid UTF-8 in string",
                    first_invalid_utf8(self.data, start, end),
                )
        if flags & STR_ESCAPE != 0:
            var err_pos = start
            var code = validate_escapes(
                self.data, start, end, self.strict_surrogates, err_pos
            )
            if code == ESC_TRAILING_BACKSLASH:
                raise self.error_at("trailing backslash in string", err_pos)
            if code == ESC_BAD_CHAR:
                raise self.error_at("invalid escape", err_pos)
            if code == ESC_LONE_SURROGATE:
                raise self.error_at("unpaired surrogate escape", err_pos)
            if code != ESC_OK:
                raise self.error_at("invalid \\u escape", err_pos)

    @always_inline
    def _string_bounds_at_quote(mut self) raises -> Tuple[Int, Int, UInt8]:
        """The same, for a caller that has already seen the quote.

        `next_member` has to look at the byte anyway to tell a key from
        a closing brace, so re-running the whitespace scan and
        re-reading the byte to confirm what it just proved is work
        nobody asked for.
        """
        var start = self.pos + 1
        var scanned = self._scan_string(start)
        var end = scanned[0]
        var flags = scanned[1]
        if end < 0:
            raise self.error_at("unterminated string", self.pos)
        self.pos = end + 1
        if flags != 0:
            self._validate_string_flags(start, end, flags)
        return (start, end, flags)

    @always_inline
    def read_raw_string_span(mut self) raises -> Span[UInt8, Self.origin]:
        """Validate one JSON string literal and return its raw quoted bytes.

        Zero-allocation: returns a slice into `self.data` spanning the
        opening and closing quotes, after verifying control bytes, UTF-8,
        and escapes (including surrogate pairing when `strict_surrogates`
        is set).
        """
        var bounds = self._string_bounds()
        return self.data[bounds[0] - 1 : bounds[1] + 1]

    def read_string(mut self) raises -> String:
        var bounds = self._string_bounds()
        if bounds[2] & STR_ESCAPE == 0:
            return String(unsafe_from_utf8=self.data[bounds[0] : bounds[1]])
        var expanded = unescape_json_string_span(
            self.data, bounds[0], bounds[1]
        )
        return String(unsafe_from_utf8=expanded)

    @always_inline
    def read_string_bounds(mut self) raises -> Tuple[Int, Int, Bool]:
        """Consume a JSON string and return `(start, end, escaped)` byte bounds.

        Validates control bytes, escapes, and UTF-8 without allocating a
        `String`. Clean strings (`escaped == False`) can be sliced directly
        from `self.data[start:end]`.
        """
        var bounds = self._string_bounds_at_quote()
        return (bounds[0], bounds[1], (bounds[2] & STR_ESCAPE) != 0)

    @always_inline
    def read_key(mut self) raises -> KeySpan:
        """Consume an object key and its colon, without materializing it.

        A key is compared against a field name far more often than it
        is kept, and building a `String` for each comparison is what
        made the old read path allocate on the order of the square of
        the field count per record.
        """
        var bounds = self._string_bounds_at_quote()
        if self.peek() != UInt8(ord(":")):
            raise self.error("expected ':' after object key")
        self.pos += 1
        return KeySpan(bounds[0], bounds[1], bounds[2] & STR_ESCAPE != 0)

    @always_inline
    def key_matches[name: StaticString](self, key: KeySpan) -> Bool:
        """Whether an unescaped key spells `name`, using SWAR word loads.

        Takes `self` immutably and the name as a parameter, both for
        the same reason: this runs inside a comptime-unrolled loop over
        a struct's fields, and a method that could mutate the reader
        forces the compiler to reload its span and position after every
        call in that loop. With the name known at compile time the
        length test is a comparison against a constant, and the body
        compares 8/4/2/1-byte chunks with single word compares.
        """
        comptime wanted = name.as_bytes()
        comptime width = len(wanted)
        if key.end - key.start != width:
            return False
        var ptr = self.data.unsafe_ptr().unsafe_offset(key.start)
        comptime full8 = width // 8
        comptime for i in range(full8):
            comptime off = i * 8
            comptime exp8 = bitcast[DType.uint64, 1](
                SIMD[DType.uint8, 8](
                    wanted[off],
                    wanted[off + 1],
                    wanted[off + 2],
                    wanted[off + 3],
                    wanted[off + 4],
                    wanted[off + 5],
                    wanted[off + 6],
                    wanted[off + 7],
                )
            )
            var got8 = bitcast[DType.uint64, 1](
                ptr.unsafe_load[width=8, alignment=1](off)
            )
            if got8 != exp8:
                return False
        comptime rem8 = width - full8 * 8
        comptime off8 = full8 * 8
        comptime if rem8 >= 4:
            comptime exp4 = bitcast[DType.uint32, 1](
                SIMD[DType.uint8, 4](
                    wanted[off8],
                    wanted[off8 + 1],
                    wanted[off8 + 2],
                    wanted[off8 + 3],
                )
            )
            var got4 = bitcast[DType.uint32, 1](
                ptr.unsafe_load[width=4, alignment=1](off8)
            )
            if got4 != exp4:
                return False
        comptime rem4 = rem8 - (4 if rem8 >= 4 else 0)
        comptime off4 = off8 + (4 if rem8 >= 4 else 0)
        comptime if rem4 >= 2:
            comptime exp2 = bitcast[DType.uint16, 1](
                SIMD[DType.uint8, 2](wanted[off4], wanted[off4 + 1])
            )
            var got2 = bitcast[DType.uint16, 1](
                ptr.unsafe_load[width=2, alignment=1](off4)
            )
            if got2 != exp2:
                return False
        comptime rem2 = rem4 - (2 if rem4 >= 2 else 0)
        comptime off2 = off4 + (2 if rem4 >= 2 else 0)
        comptime if rem2 == 1:
            if ptr.unsafe_offset(off2)[] != wanted[off2]:
                return False
        return True

    def key_equals(mut self, key: KeySpan, name: StaticString) -> Bool:
        """Whether a key spells `name`, expanding escapes if it has any.

        The escaped case is why this takes `self` mutably: the key is
        unescaped into the reader's scratch buffer before comparing, so
        that a key written `"\u0061"` still matches a field named `a`.
        Callers on the hot path go through `key_matches` and only reach
        here when the key actually carries an escape.
        """
        var wanted = name.as_bytes()
        if not key.escaped:
            if key.end - key.start != len(wanted):
                return False
            var ptr = self.data.unsafe_ptr()
            for i in range(len(wanted)):
                if ptr[unsafe_offset=key.start + i] != wanted[i]:
                    return False
            return True
        self.scratch = unescape_json_string_span(self.data, key.start, key.end)
        if len(self.scratch) != len(wanted):
            return False
        for i in range(len(wanted)):
            if self.scratch[i] != wanted[i]:
                return False
        return True

    def key_text(mut self, key: KeySpan) raises -> String:
        """A key as a `String`, for the cases that must keep it."""
        if not key.escaped:
            return String(unsafe_from_utf8=self.data[key.start : key.end])
        var expanded = unescape_json_string_span(self.data, key.start, key.end)
        return String(unsafe_from_utf8=expanded)

    # --- scalars -----------------------------------------------------

    @always_inline
    def read_bool(mut self) raises -> Bool:
        comptime _WORD_TRUE = bitcast[DType.uint32, 1](
            SIMD[DType.uint8, 4](0x74, 0x72, 0x75, 0x65)
        )
        comptime _WORD_FALS = bitcast[DType.uint32, 1](
            SIMD[DType.uint8, 4](0x66, 0x61, 0x6C, 0x73)
        )
        var c = self.peek()
        var n = len(self.data)
        var ptr = self.data.unsafe_ptr()
        if c == UInt8(ord("t")):
            if (
                self.pos + 4 <= n
                and bitcast[DType.uint32, 1](
                    ptr.unsafe_load[width=4, alignment=1](self.pos)
                )
                == _WORD_TRUE
            ):
                self.pos += 4
                return True
            raise self.error("expected 'true' literal")
        if c == UInt8(ord("f")):
            if (
                self.pos + 5 <= n
                and bitcast[DType.uint32, 1](
                    ptr.unsafe_load[width=4, alignment=1](self.pos)
                )
                == _WORD_FALS
                and ptr.unsafe_offset(self.pos + 4)[] == UInt8(0x65)
            ):
                self.pos += 5
                return False
            raise self.error("expected 'false' literal")
        raise self.error("expected a boolean")

    @always_inline
    def read_null(mut self) raises:
        comptime _WORD_NULL = bitcast[DType.uint32, 1](
            SIMD[DType.uint8, 4](0x6E, 0x75, 0x6C, 0x6C)
        )
        self.skip_ws()
        var ptr = self.data.unsafe_ptr()
        if (
            self.pos + 4 <= len(self.data)
            and bitcast[DType.uint32, 1](
                ptr.unsafe_load[width=4, alignment=1](self.pos)
            )
            == _WORD_NULL
        ):
            self.pos += 4
            return
        raise self.error("expected 'null' literal")

    @always_inline
    def try_null(mut self) raises -> Bool:
        """Consume `null` if that is what comes next."""
        comptime _WORD_NULL = bitcast[DType.uint32, 1](
            SIMD[DType.uint8, 4](0x6E, 0x75, 0x6C, 0x6C)
        )
        if self.peek() != UInt8(ord("n")):
            return False
        var ptr = self.data.unsafe_ptr()
        if (
            self.pos + 4 <= len(self.data)
            and bitcast[DType.uint32, 1](
                ptr.unsafe_load[width=4, alignment=1](self.pos)
            )
            == _WORD_NULL
        ):
            self.pos += 4
            return True
        raise self.error("expected 'null' literal")

    @always_inline
    def read_int[dtype: DType](mut self) raises -> Scalar[dtype]:
        """Read an integer field.

        Most integers in a document are a handful of digits, and
        reaching them through the full number scanner costs four
        outlined calls: the scanner walks the digits once to check the
        grammar and again to accumulate, peeks for an eight-digit SWAR
        block that a short integer never has, and hands back a
        forty-eight byte token that the range check then unpacks.

        The path below commits only when it has itself established the
        whole token: an optional minus, either `0` or a leading digit
        in 1-9 with at most eighteen digits so the accumulator cannot
        overflow, and a terminator that cannot continue a number.
        Everything else -- `-0`, a fraction, an exponent, a leading
        zero, nineteen digits or more -- falls through to the scanner,
        which stays the only authority on the grammar, the messages and
        the offsets they carry.
        """
        self.skip_ws()
        var n = len(self.data)
        var ptr = self.data.unsafe_ptr()
        var p = self.pos
        var negative = p < n and ptr[unsafe_offset=p] == UInt8(ord("-"))
        var start = p + Int(negative)
        if start < n:
            var lead = ptr[unsafe_offset=start]
            if lead == UInt8(ord("0")) and not negative:
                var i = start + 1
                var after = ptr[unsafe_offset=i] if i < n else UInt8(0)
                if not (
                    (after >= UInt8(ord("0")) and after <= UInt8(ord("9")))
                    or after == UInt8(ord("."))
                    or after == UInt8(ord("e"))
                    or after == UInt8(ord("E"))
                ):
                    self.pos = i
                    return Scalar[dtype](0)
            elif lead > UInt8(ord("0")) and lead <= UInt8(ord("9")):
                var acc = UInt64(lead) - UInt64(ord("0"))
                var i = start + 1
                while i < n and i - start < 18:
                    var c = ptr[unsafe_offset=i]
                    if c < UInt8(ord("0")) or c > UInt8(ord("9")):
                        break
                    acc = acc * 10 + UInt64(c) - UInt64(ord("0"))
                    i += 1
                var after = ptr[unsafe_offset=i] if i < n else UInt8(0)
                if not (
                    (after >= UInt8(ord("0")) and after <= UInt8(ord("9")))
                    or after == UInt8(ord("."))
                    or after == UInt8(ord("e"))
                    or after == UInt8(ord("E"))
                ):
                    self.pos = i
                    return _narrow[dtype](acc, negative)
        var parsed = parse_int_checked[dtype](self.data, self.pos, n)
        self.pos = parsed[1]
        return parsed[0]

    @always_inline
    def read_float[dtype: DType](mut self) raises -> Scalar[dtype]:
        self.skip_ws()
        var parsed = parse_float_span(self.data, self.pos, len(self.data))
        self.pos = parsed[1]
        return Scalar[dtype](parsed[0])

    # --- skipping ----------------------------------------------------

    def skip_value(mut self) raises -> Tuple[Int, Int]:
        """Consume one value without binding it. Returns its byte range.

        Used for a member no field wants, On-Demand navigation, and to
        hand a subtree to a type that parses itself. Containers are
        skipped with a 64-byte SIMD CLMUL structural walker that enforces
        full RFC 8259 validation (grammar, escapes, control bytes, UTF-8,
        and nesting depth) without recursion or heap allocation.
        """
        self.skip_ws()
        var start = self.pos
        var c = self.peek()
        if c == UInt8(ord("{")) or c == UInt8(ord("[")):
            return self._skip_container_simd(start)
        elif c == _QUOTE:
            _ = self._string_bounds_at_quote()
        elif c == UInt8(ord("t")) or c == UInt8(ord("f")):
            _ = self.read_bool()
        elif c == UInt8(ord("n")):
            self.read_null()
        else:
            var token = scan_number(self.data, self.pos, len(self.data))
            if token.kind == NUM_INVALID:
                if token.err == NUM_ERR_LEADING_ZERO:
                    raise self.error_at("leading zeros in number", token.end)
                raise self.error_at("invalid number", token.end)
            self.pos = token.end
        return (start, self.pos)

    def _skip_container_simd(
        mut self, start_pos: Int
    ) raises -> Tuple[Int, Int]:
        """Skip and validate one JSON object or array using 64-byte SIMD
        structural classification, hardware CLMUL string masking, and
        Keiser-Lemire UTF-8 validation."""
        comptime ST_VAL = 0
        comptime ST_OBJ_FIRST = 1
        comptime ST_OBJ_KEY = 2
        comptime ST_OBJ_COLON = 3
        comptime ST_OBJ_VAL = 4
        comptime ST_OBJ_AFTER = 5
        comptime ST_ARR_FIRST = 6
        comptime ST_ARR_VAL = 7
        comptime ST_ARR_AFTER = 8
        comptime _WORD_TRUE = bitcast[DType.uint32, 1](
            SIMD[DType.uint8, 4](0x74, 0x72, 0x75, 0x65)
        )
        comptime _WORD_FALS = bitcast[DType.uint32, 1](
            SIMD[DType.uint8, 4](0x66, 0x61, 0x6C, 0x73)
        )
        comptime _WORD_NULL = bitcast[DType.uint32, 1](
            SIMD[DType.uint8, 4](0x6E, 0x75, 0x6C, 0x6C)
        )
        comptime W = SIMD[DType.uint8, 64]

        var ptr = self.data.unsafe_ptr()
        var n = len(self.data)
        var i = start_pos
        var rel_depth = 0
        var stack_bits: UInt64 = 0
        var overflow_stack = List[UInt8]()
        var state = ST_VAL

        var prev_in_string: UInt64 = 0
        var prev_escape: UInt64 = 0
        var prev_scalar: UInt64 = 0
        var str_start = -1
        var str_has_bslash = False
        var utf8_state: UInt32 = 0
        var utf8_err: UInt8 = 0

        while i < n:
            var chunk: W
            var valid_len: Int
            var is_tail = i + 64 > n
            if not is_tail:
                chunk = ptr.unsafe_load[width=64, alignment=1](i)
                valid_len = 64
            else:
                chunk = W(0x20)
                valid_len = n - i
                for k in range(valid_len):
                    chunk[k] = ptr[unsafe_offset=i + k]

            var classified = classify_chunk(chunk)
            var quote_mask = pack_bits[dtype=DType.uint64](classified.eq(W(1)))
            var bslash_mask = pack_bits[dtype=DType.uint64](classified.eq(W(2)))

            # Fast path A: entire 64-byte chunk sits inside a clean string.
            if (
                not is_tail
                and quote_mask == 0
                and bslash_mask == 0
                and prev_in_string != 0
                and prev_escape == 0
            ):
                if pack_bits[dtype=DType.uint64](chunk.lt(W(0x20))) != 0:
                    raise self.error_at("control character in string", i)
                if chunk.ge(W(0x80)).reduce_or():
                    utf8_check_64_state(chunk, utf8_state, utf8_err)
                elif utf8_state != 0:
                    if (utf8_state >> 24) != 0:
                        utf8_err = 1
                    utf8_state = 0
                if utf8_err != 0:
                    raise self.error_at("invalid UTF-8 in string", i)
                prev_scalar = 0
                i += 64
                continue

            var struct_mask = pack_bits[dtype=DType.uint64](
                (classified & W(0x1C)).ne(W(0))
            )
            var ws_mask = pack_bits[dtype=DType.uint64](
                (classified & W(0x60)).ne(W(0))
            )

            var escape_mask = find_escape_mask64(bslash_mask, prev_escape)
            var unescaped_quotes = quote_mask & ~escape_mask
            var in_string_mask = prefix_xor64(unescaped_quotes) ^ prev_in_string
            var ctrl_in_str = (
                pack_bits[dtype=DType.uint64](chunk.lt(W(0x20)))
                & in_string_mask
            )
            var non_scalar = (
                struct_mask | ws_mask | in_string_mask | unescaped_quotes
            )
            var scalar_mask = ~non_scalar
            var pseudo = scalar_mask & ~((scalar_mask << 1) | prev_scalar)
            var emit_mask = (
                (struct_mask & ~in_string_mask) | unescaped_quotes | pseudo
            )
            if is_tail and valid_len < 64:
                var tail_valid = (UInt64(1) << UInt64(valid_len)) - 1
                emit_mask &= tail_valid
                ctrl_in_str &= tail_valid

            var m = emit_mask
            while m != 0:
                var off = Int(count_trailing_zeros(m))
                m &= m - 1
                var pos = i + off

                if str_start >= 0:
                    # Closing quote of an open string.
                    if str_start >= i:
                        var rel_s = str_start - i
                        var span_mask = ((UInt64(1) << UInt64(off)) - 1) & ~(
                            (UInt64(1) << UInt64(rel_s)) - 1
                        )
                        if (bslash_mask & span_mask) != 0:
                            str_has_bslash = True
                    else:
                        if (
                            bslash_mask & ((UInt64(1) << UInt64(off)) - 1)
                        ) != 0:
                            str_has_bslash = True
                    if str_has_bslash:
                        var err_pos = str_start
                        var code = validate_escapes(
                            self.data,
                            str_start,
                            pos,
                            self.strict_surrogates,
                            err_pos,
                        )
                        if code != ESC_OK:
                            if code == ESC_TRAILING_BACKSLASH:
                                raise self.error_at(
                                    "trailing backslash in string", err_pos
                                )
                            if code == ESC_BAD_CHAR:
                                raise self.error_at("invalid escape", err_pos)
                            if code == ESC_LONE_SURROGATE:
                                raise self.error_at(
                                    "unpaired surrogate escape", err_pos
                                )
                            raise self.error_at("invalid \\u escape", err_pos)
                    str_start = -1
                    str_has_bslash = False
                    if state == ST_OBJ_FIRST or state == ST_OBJ_KEY:
                        state = ST_OBJ_COLON
                    else:
                        var parent_is_obj: Bool
                        if rel_depth <= 64:
                            parent_is_obj = (
                                (stack_bits >> UInt64(rel_depth - 1)) & 1
                            ) != 0
                        else:
                            parent_is_obj = overflow_stack[rel_depth - 65] != 0
                        state = ST_OBJ_AFTER if parent_is_obj else ST_ARR_AFTER
                    continue

                var c = ptr[unsafe_offset=pos]
                if c == _QUOTE:
                    if (
                        state != ST_OBJ_FIRST
                        and state != ST_OBJ_KEY
                        and state != ST_OBJ_VAL
                        and state != ST_ARR_FIRST
                        and state != ST_ARR_VAL
                    ):
                        raise self.error_at("unexpected string", pos)
                    str_start = pos + 1
                    str_has_bslash = False
                elif c == UInt8(ord("{")) or c == UInt8(ord("[")):
                    if (
                        state != ST_VAL
                        and state != ST_OBJ_VAL
                        and state != ST_ARR_FIRST
                        and state != ST_ARR_VAL
                    ):
                        raise self.error_at("unexpected container start", pos)
                    var is_obj = c == UInt8(ord("{"))
                    rel_depth += 1
                    if self.depth + rel_depth > self.max_depth:
                        raise self.error_at(
                            "nesting depth exceeds " + String(self.max_depth),
                            pos,
                        )
                    if rel_depth <= 64:
                        var bit = UInt64(1) << UInt64(rel_depth - 1)
                        if is_obj:
                            stack_bits |= bit
                        else:
                            stack_bits &= ~bit
                    else:
                        overflow_stack.append(UInt8(1) if is_obj else UInt8(0))
                    state = ST_OBJ_FIRST if is_obj else ST_ARR_FIRST
                elif c == UInt8(ord("}")) or c == UInt8(ord("]")):
                    var is_brace = c == UInt8(ord("}"))
                    if is_brace:
                        if state != ST_OBJ_FIRST and state != ST_OBJ_AFTER:
                            raise self.error_at("unexpected '}'", pos)
                    else:
                        if state != ST_ARR_FIRST and state != ST_ARR_AFTER:
                            raise self.error_at("unexpected ']'", pos)
                    if rel_depth > 64:
                        _ = overflow_stack.pop()
                    rel_depth -= 1
                    if rel_depth == 0:
                        var valid_before = (UInt64(1) << UInt64(off)) - 1
                        if (ctrl_in_str & valid_before) != 0:
                            raise self.error_at(
                                "control character in string", i
                            )
                        var non_ascii_before = (
                            pack_bits[dtype=DType.uint64](chunk.ge(W(0x80)))
                            & valid_before
                        )
                        if non_ascii_before != 0 or utf8_state != 0:
                            var end_vec = W(0x20)
                            for k in range(off + 1):
                                end_vec[k] = ptr[unsafe_offset=i + k]
                            utf8_check_64_state(end_vec, utf8_state, utf8_err)
                            if utf8_err != 0 or (utf8_state >> 24) != 0:
                                raise self.error_at(
                                    "invalid UTF-8 in string", i
                                )
                        self.pos = pos + 1
                        return (start_pos, self.pos)
                    var parent_is_obj: Bool
                    if rel_depth <= 64:
                        parent_is_obj = (
                            (stack_bits >> UInt64(rel_depth - 1)) & 1
                        ) != 0
                    else:
                        parent_is_obj = overflow_stack[rel_depth - 65] != 0
                    state = ST_OBJ_AFTER if parent_is_obj else ST_ARR_AFTER
                elif c == UInt8(ord(":")):
                    if state != ST_OBJ_COLON:
                        raise self.error_at("unexpected ':'", pos)
                    state = ST_OBJ_VAL
                elif c == UInt8(ord(",")):
                    if state == ST_OBJ_AFTER:
                        state = ST_OBJ_KEY
                    elif state == ST_ARR_AFTER:
                        state = ST_ARR_VAL
                    else:
                        raise self.error_at("unexpected ','", pos)
                else:
                    # Primitive token (true / false / null / number).
                    if (
                        state != ST_OBJ_VAL
                        and state != ST_ARR_FIRST
                        and state != ST_ARR_VAL
                    ):
                        raise self.error_at("unexpected token", pos)
                    var end_p: Int
                    if c == UInt8(ord("t")):
                        if (
                            pos + 4 <= n
                            and bitcast[DType.uint32, 1](
                                ptr.unsafe_load[width=4, alignment=1](pos)
                            )
                            == _WORD_TRUE
                        ):
                            end_p = pos + 4
                        else:
                            raise self.error_at("expected 'true' literal", pos)
                    elif c == UInt8(ord("f")):
                        if (
                            pos + 5 <= n
                            and bitcast[DType.uint32, 1](
                                ptr.unsafe_load[width=4, alignment=1](pos)
                            )
                            == _WORD_FALS
                            and ptr[unsafe_offset=pos + 4] == UInt8(0x65)
                        ):
                            end_p = pos + 5
                        else:
                            raise self.error_at("expected 'false' literal", pos)
                    elif c == UInt8(ord("n")):
                        if (
                            pos + 4 <= n
                            and bitcast[DType.uint32, 1](
                                ptr.unsafe_load[width=4, alignment=1](pos)
                            )
                            == _WORD_NULL
                        ):
                            end_p = pos + 4
                        else:
                            raise self.error_at("expected 'null' literal", pos)
                    elif c >= UInt8(ord("1")) and c <= UInt8(ord("9")):
                        var p = pos + 1
                        while p < n:
                            var d = ptr[unsafe_offset=p]
                            if d < UInt8(ord("0")) or d > UInt8(ord("9")):
                                break
                            p += 1
                        if p < n and (
                            ptr[unsafe_offset=p] == UInt8(ord("."))
                            or ptr[unsafe_offset=p] == UInt8(ord("e"))
                            or ptr[unsafe_offset=p] == UInt8(ord("E"))
                        ):
                            var tok = scan_number(self.data, pos, n)
                            if tok.kind == NUM_INVALID:
                                raise self.error_at("invalid number", tok.end)
                            end_p = tok.end
                        else:
                            end_p = p
                    else:
                        var tok = scan_number(self.data, pos, n)
                        if tok.kind == NUM_INVALID:
                            if tok.err == NUM_ERR_LEADING_ZERO:
                                raise self.error_at(
                                    "leading zeros in number", tok.end
                                )
                            raise self.error_at("invalid number", tok.end)
                        end_p = tok.end
                    if end_p < n:
                        var delim = ptr[unsafe_offset=end_p]
                        if not (
                            delim == UInt8(0x20)
                            or delim == UInt8(0x0A)
                            or delim == UInt8(0x0D)
                            or delim == UInt8(0x09)
                            or delim == UInt8(ord(","))
                            or delim == UInt8(ord("}"))
                            or delim == UInt8(ord("]"))
                        ):
                            raise self.error_at(
                                "unexpected character after value", end_p
                            )
                    var parent_is_obj: Bool
                    if rel_depth <= 64:
                        parent_is_obj = (
                            (stack_bits >> UInt64(rel_depth - 1)) & 1
                        ) != 0
                    else:
                        parent_is_obj = overflow_stack[rel_depth - 65] != 0
                    state = ST_OBJ_AFTER if parent_is_obj else ST_ARR_AFTER

            # End of chunk (container still open): validate chunk control + UTF-8.
            if ctrl_in_str != 0:
                raise self.error_at("control character in string", i)
            if chunk.ge(W(0x80)).reduce_or():
                utf8_check_64_state(chunk, utf8_state, utf8_err)
            elif utf8_state != 0:
                if (utf8_state >> 24) != 0:
                    utf8_err = 1
                utf8_state = 0
            if utf8_err != 0:
                raise self.error_at("invalid UTF-8 in string", i)

            if str_start >= 0:
                if str_start >= i:
                    var rel_s = str_start - i
                    if rel_s < 64:
                        var tail_mask = ~((UInt64(1) << UInt64(rel_s)) - 1)
                        if (bslash_mask & tail_mask) != 0:
                            str_has_bslash = True
                else:
                    if bslash_mask != 0:
                        str_has_bslash = True

            prev_in_string = UInt64(0) - ((in_string_mask >> 63) & 1)
            prev_scalar = scalar_mask >> 63
            i += 64

        raise self.error_at("unterminated container", start_pos)

    # --- zero-allocation validated compact copying -------------------

    def write_string_array_into(mut self, mut w: JsonWriter) raises:
        """Validate an RFC 8259 JSON string array and write compact JSON into `w`.

        Zero heap allocations: every element is validated in place via
        the SIMD string scanner (control characters, UTF-8, escapes, and
        surrogate pairing when `strict_surrogates` is enabled) and copied
        verbatim as a raw quoted span into `w`. Rejects non-string
        elements, trailing commas, and trailing content after `]`.
        """
        self.expect_array_begin()
        w.write_byte(UInt8(ord("[")))
        var first = True
        while self.next_element(first):
            if not first:
                w.write_byte(UInt8(ord(",")))
            first = False
            w.write_bytes(self.read_raw_string_span())
        w.write_byte(UInt8(ord("]")))
        self.expect_end()

    def write_compact_into(mut self, mut w: JsonWriter) raises:
        """Validate one RFC 8259 JSON document and write compact JSON into `w`.

        Zero heap allocations: validates structure, nesting depth,
        numbers, UTF-8, and escapes while stripping insignificant
        whitespace and copying validated tokens straight into `w`.
        """
        self._write_compact_value(w)
        self.expect_end()

    def _write_compact_value(mut self, mut w: JsonWriter) raises:
        var c = self.peek()
        if c == UInt8(ord("{")):
            self.expect_object_begin()
            w.write_byte(UInt8(ord("{")))
            var first = True
            while self.next_member(first):
                if not first:
                    w.write_byte(UInt8(ord(",")))
                first = False
                var key = self.read_key()
                w.write_bytes(self.data[key.start - 1 : key.end + 1])
                w.write_byte(UInt8(ord(":")))
                self._write_compact_value(w)
            w.write_byte(UInt8(ord("}")))
        elif c == UInt8(ord("[")):
            self.expect_array_begin()
            w.write_byte(UInt8(ord("[")))
            var first = True
            while self.next_element(first):
                if not first:
                    w.write_byte(UInt8(ord(",")))
                first = False
                self._write_compact_value(w)
            w.write_byte(UInt8(ord("]")))
        elif c == _QUOTE:
            w.write_bytes(self.read_raw_string_span())
        elif c == UInt8(ord("t")) or c == UInt8(ord("f")):
            w.write_bool(self.read_bool())
        elif c == UInt8(ord("n")):
            self.read_null()
            w.write_comptime_bytes["null"]()
        else:
            var start = self.pos
            var token = scan_number(self.data, start, len(self.data))
            if token.kind == NUM_INVALID:
                if token.err == NUM_ERR_LEADING_ZERO:
                    raise self.error_at("leading zeros in number", token.end)
                raise self.error_at("invalid number", token.end)
            w.write_bytes(self.data[start : token.end])
            self.pos = token.end


def write_validated_string_array(
    mut w: JsonWriter,
    data: Span[UInt8, _],
    *,
    strict_surrogates: Bool = False,
) raises:
    """Validate an RFC 8259 JSON string array and write compact JSON into `w`.

    Zero-allocation fast path for splicing pre-encoded JSON string arrays
    (such as database `json`/`jsonb` tag columns) directly into a
    `JsonWriter` without building a `List[String]` or `Document` tape.
    """
    var reader = JsonReader(data, strict_surrogates=strict_surrogates)
    reader.write_string_array_into(w)


def write_validated_json(
    mut w: JsonWriter,
    data: Span[UInt8, _],
    *,
    max_depth: Int = DEFAULT_MAX_DEPTH,
    strict_surrogates: Bool = False,
) raises:
    """Validate an RFC 8259 JSON document and write compact JSON into `w`.

    Zero-allocation fast path for validating and compacting pre-encoded
    JSON bytes directly into a `JsonWriter` without building a `Document`
    tape.
    """
    var reader = JsonReader(
        data, max_depth=max_depth, strict_surrogates=strict_surrogates
    )
    reader.write_compact_into(w)
