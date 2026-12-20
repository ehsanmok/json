# json - JsonWriter: the byte-level serialization sink.
#
# Every serialization path in the library emits through this type. It
# exists because the previous write path had no buffer at all: each node
# returned a fresh `String` that its parent concatenated, so a leaf's
# bytes were copied once per ancestor level, and string escaping built a
# heap `String` per input byte. Serializing a 47 KB document ran at
# ~110 MB/s as a result.
#
# The shape is the one both fast Mojo JSON libraries converge on:
#
#   * One `List[Byte]` whose *length* is set upfront with
#     `unsafe_uninit_length`, plus a `pos` cursor. This is not an
#     append-with-growth list -- `ensure()` is a cold escape hatch for
#     when the caller's size estimate was short, not the growth policy.
#   * `unsafe_memcpy` for spans, unaligned word stores for the fixed
#     literals (`null` / `true` / `false`).
#   * A SIMD pass to decide whether a string needs escaping at all;
#     the common answer is no, and then the whole string is one memcpy
#     between two quote bytes.
#   * Integers written backwards, two digits per step, out of a
#     100-entry pair table.
#   * `finish()` moves the buffer out. No copy.
#
# Using raw pointer stores rather than bounds-checked `List` indexing
# also sidesteps the Mojo stdlib's `ASSERT=safe` bounds checks, which
# `docs/performance.md` measures at ~20-37% on these workloads and which
# a consumer running plain `mojo run` cannot switch off.

from std.bit import count_leading_zeros, count_trailing_zeros
from std.builtin.globals import global_constant
from std.collections import List
from std.memory import bitcast, unsafe_memcpy
from std.memory.unsafe import pack_bits
from std.sys.info import simd_width_of
from std.utils.numerics import isfinite

from .dtoa import shortest_digits, to_decimal


comptime _SCAN_W = simd_width_of[DType.uint8]()

# The hundred two-digit decimal strings, in two forms.
#
# `_DIGIT_PAIRS` is text, so reading an entry is a load from the
# binary's constant data. `_DIGIT_PAIRS_ARRAY` is a `comptime` array,
# and `materialize` copies all two hundred bytes into the caller's
# frame before indexing it.
#
# The integer writer wants the text: dropping the copy took
# `document@100 serialize` from 37.3 to 31.1 us. The exponent writer
# measured 4 ns per float *slower* on the text, and slower again on
# plain division, so it keeps the array. Both were measured with
# `pixi run -e dev bench-serde`; the pairing is deliberate, and
# `test_writer` checks the two forms hold the same digits.
comptime _DIGIT_PAIRS: StaticString = (
    "00010203040506070809"  # 00 - 09
    "10111213141516171819"  # 10 - 19
    "20212223242526272829"  # 20 - 29
    "30313233343536373839"  # 30 - 39
    "40414243444546474849"  # 40 - 49
    "50515253545556575859"  # 50 - 59
    "60616263646566676869"  # 60 - 69
    "70717273747576777879"  # 70 - 79
    "80818283848586878889"  # 80 - 89
    "90919293949596979899"  # 90 - 99
)

comptime _DIGIT_PAIRS_ARRAY = _make_digit_pairs()
comptime _HEX = "0123456789abcdef".as_bytes()

comptime _QUOTE = UInt8(0x22)
comptime _SOLIDUS = UInt8(0x2F)
comptime _BACKSLASH = UInt8(0x5C)
comptime _SPACE = UInt8(0x20)


@always_inline
def _digit_pair(value: Int) -> SIMD[DType.uint8, 2]:
    """The two ASCII digits of `value`, for `value` in `[0, 100)`."""
    return _DIGIT_PAIRS.unsafe_ptr().unsafe_load[width=2, alignment=1](
        value * 2
    )


def _make_digit_pairs(out s: Array[SIMD[DType.uint8, 2], 100]):
    s = Array[SIMD[DType.uint8, 2], 100](uninitialized=True)
    for i in range(100):
        s[i] = SIMD[DType.uint8, 2](
            UInt8(0x30 + (i // 10)), UInt8(0x30 + (i % 10))
        )


comptime _POW10_THRESHOLDS = _make_pow10_thresholds()


def _make_pow10_thresholds(out t: Array[UInt64, 21]):
    t = Array[UInt64, 21](uninitialized=True)
    var p: UInt64 = 1
    for i in range(20):
        t[i] = p
        p *= 10
    t[20] = UInt64.max


@always_inline
def _int_digits(v: UInt64) -> Int:
    """Branchless O(1) decimal digit count via `clz` + static `.rodata` table.
    """
    var approx = ((64 - Int(count_leading_zeros(v | 1))) * 1233) >> 12
    ref tbl = global_constant[_POW10_THRESHOLDS]()
    return approx + 1 - Int(v < tbl[approx])


@always_inline
def _write_4_digits[o: MutOrigin](dst: Pointer[UInt8, o], v: UInt32):
    """Write exactly 4 zero-padded decimal digits of `v` (< 10000)."""
    var hi = Int(v // 100)
    var lo = Int(v - UInt32(hi) * 100)
    dst.unsafe_store[width=2, alignment=1](0, _digit_pair(hi))
    dst.unsafe_store[width=2, alignment=1](2, _digit_pair(lo))


@always_inline
def _write_8_digits[o: MutOrigin](dst: Pointer[UInt8, o], v: UInt32):
    """Write exactly 8 zero-padded decimal digits of `v` (< 10^8)."""
    var hi4 = v // 10_000
    var lo4 = v - hi4 * 10_000
    _write_4_digits(dst, hi4)
    _write_4_digits(dst.unsafe_offset(4), lo4)


@always_inline
def _write_uint_at[
    o: MutOrigin
](dst: Pointer[UInt8, o], var x: UInt64, count: Int):
    """Write `count` decimal digits of `x` into `dst[0 ..< count]` in 32-bit chunks.
    """
    if count <= 8:
        var v = UInt32(x)
        var write = count
        while write >= 2:
            var q = v // 100
            var r = Int(v - q * 100)
            v = q
            write -= 2
            dst.unsafe_store[width=2, alignment=1](write, _digit_pair(r))
        if write == 1:
            dst[] = UInt8(0x30 + Int(v))
        return
    if count <= 16:
        var hi = x // 100_000_000
        var lo = UInt32(x - hi * 100_000_000)
        _write_8_digits(dst.unsafe_offset(count - 8), lo)
        var v = UInt32(hi)
        var write = count - 8
        while write >= 2:
            var q = v // 100
            var r = Int(v - q * 100)
            v = q
            write -= 2
            dst.unsafe_store[width=2, alignment=1](write, _digit_pair(r))
        if write == 1:
            dst[] = UInt8(0x30 + Int(v))
        return
    var hi9 = x // 100_000_000
    var lo8 = UInt32(x - hi9 * 100_000_000)
    _write_8_digits(dst.unsafe_offset(count - 8), lo8)
    var hi1 = hi9 // 100_000_000
    var mid8 = UInt32(hi9 - hi1 * 100_000_000)
    _write_8_digits(dst.unsafe_offset(count - 16), mid8)
    var v = UInt32(hi1)
    var write = count - 16
    while write >= 2:
        var q = v // 100
        var r = Int(v - q * 100)
        v = q
        write -= 2
        dst.unsafe_store[width=2, alignment=1](write, _digit_pair(r))
    if write == 1:
        dst[] = UInt8(0x30 + Int(v))


def _format_finite_float[
    o: MutOrigin
](base: Pointer[UInt8, o], v: Float64) -> Int:
    """Format finite `v` into `base[0..39]`, returning bytes written.

    Kept as a free function taking only `(dst, v)` so callers never spill
    the 104-byte `JsonWriter` state across the call boundary.
    """
    var bits = bitcast[DType.uint64](v)
    var off = 0
    if (bits >> 63) != 0:
        base[] = UInt8(0x2D)
        off = 1
    var magnitude = bitcast[DType.float64](bits & (UInt64.max >> 1))
    var dst = base.unsafe_offset(off)

    if magnitude == 0.0:
        dst[] = UInt8(0x30)
        dst.unsafe_offset(1)[] = UInt8(0x2E)
        dst.unsafe_offset(2)[] = UInt8(0x30)
        return off + 3

    var dec = to_decimal(magnitude)
    var sig = dec[0]
    var exponent = dec[1]
    var count = _int_digits(sig)
    var leading = exponent + count - 1

    if leading < -4 or leading > 15:
        _write_uint_at(dst, sig, count)
        var p: Int
        if count > 1:
            var tail = dst.unsafe_load[width=16, alignment=1](1)
            dst.unsafe_store[width=16, alignment=1](2, tail)
            dst.unsafe_offset(1)[] = UInt8(0x2E)
            p = count + 1
        else:
            p = 1
        var edst = dst.unsafe_offset(p)
        edst[] = UInt8(0x65)
        var eabs = leading
        if eabs < 0:
            edst.unsafe_offset(1)[] = UInt8(0x2D)
            eabs = -eabs
        else:
            edst.unsafe_offset(1)[] = UInt8(0x2B)
        if eabs < 100:
            edst.unsafe_store[width=2, alignment=1](2, _digit_pair(eabs))
            return off + p + 4
        var hundreds = eabs // 100
        edst.unsafe_offset(2)[] = UInt8(0x30 + hundreds)
        edst.unsafe_store[width=2, alignment=1](
            3, _digit_pair(eabs - hundreds * 100)
        )
        return off + p + 5

    if exponent >= 0:
        _write_uint_at(dst, sig, count)
        if exponent > 0:
            dst.unsafe_store[width=16, alignment=1](
                count, SIMD[DType.uint8, 16](0x30)
            )
        var p = count + exponent
        dst.unsafe_offset(p)[] = UInt8(0x2E)
        dst.unsafe_offset(p + 1)[] = UInt8(0x30)
        return off + p + 2

    var integer_digits = count + exponent
    if integer_digits <= 0:
        dst[] = UInt8(0x30)
        dst.unsafe_offset(1)[] = UInt8(0x2E)
        var zeros = -integer_digits
        if zeros > 0:
            dst.unsafe_store[width=4, alignment=1](
                2, SIMD[DType.uint8, 4](0x30)
            )
        var p = 2 + zeros
        _write_uint_at(dst.unsafe_offset(p), sig, count)
        return off + p + count

    _write_uint_at(dst, sig, count)
    var tail = dst.unsafe_load[width=16, alignment=1](integer_digits)
    dst.unsafe_store[width=16, alignment=1](integer_digits + 1, tail)
    dst.unsafe_offset(integer_digits)[] = UInt8(0x2E)
    return off + count + 1


def needs_escape(b: Span[UInt8, _]) -> Bool:
    """True if any byte requires escaping in a JSON string literal.

    One SIMD pass testing `== '"'`, `== '\\'` and `< 0x20` per byte. The
    answer is almost always False, which is what makes the memcpy fast
    path in `write_string` worth having.
    """
    var n = len(b)
    var ptr = b.unsafe_ptr()
    var i = 0
    var q = SIMD[DType.uint8, _SCAN_W](_QUOTE)
    var bs = SIMD[DType.uint8, _SCAN_W](_BACKSLASH)
    var sp = SIMD[DType.uint8, _SCAN_W](_SPACE)
    while i + _SCAN_W <= n:
        var chunk = ptr.unsafe_load[width=_SCAN_W](i)
        var hit = chunk.eq(q) | chunk.eq(bs) | chunk.lt(sp)
        if Int(pack_bits(hit)) != 0:
            return True
        i += _SCAN_W
    while i < n:
        var c = b[i]
        if c == _QUOTE or c == _BACKSLASH or c < _SPACE:
            return True
        i += 1
    return False


struct JsonWriter(Movable):
    """Append-only JSON byte sink over a pre-sized buffer.

    Construct with a capacity estimate, write, then `finish()`. The
    estimate does not have to be right -- `ensure` grows the buffer when
    it is short -- but a good estimate means the hot path never checks
    anything but the cursor.

    Example:
        var w = JsonWriter(capacity=64)
        w.begin_object()
        w.key("name")
        w.write_string("Ada")
        w.end_object()
        var out = w^.finish_string()
    """

    var buf: List[UInt8]
    var pos: Int
    # Non-empty enables pretty output: containers break lines and nest
    # by `indent` per level. Empty (the default) is compact.
    var indent: String
    var pretty: Bool
    """Whether `indent` is non-empty, hoisted so the compact path is one
    predictable branch per child rather than a string length check."""
    var depth: Int
    # True once the current container has at least one member, so the
    # next `key`/value knows whether to emit a leading comma. Stacked in
    # `_depth_flags`, one bit per open container.
    var _has_member: Bool
    var _depth_flags: List[Bool]

    def __init__(out self, *, capacity: Int = 256):
        if capacity > 0:
            self.buf = List[UInt8](unsafe_uninit_length=capacity)
        else:
            self.buf = List[UInt8]()
        self.pos = 0
        self.indent = String()
        self.pretty = False
        self.depth = 0
        self._has_member = False
        self._depth_flags = List[Bool]()

    def __init__(out self, *, capacity: Int = 256, indent: String):
        """Pretty-printing writer. `indent` is one level of indentation."""
        if capacity > 0:
            self.buf = List[UInt8](unsafe_uninit_length=capacity)
        else:
            self.buf = List[UInt8]()
        self.pos = 0
        self.pretty = indent.byte_length() > 0
        self.indent = indent
        self.depth = 0
        self._has_member = False
        self._depth_flags = List[Bool]()

    def __init__(out self, var buf: List[UInt8]):
        """Adopt a caller-owned buffer, so allocations can be reused."""
        self.buf = buf^
        self.pos = 0
        self.indent = String()
        self.pretty = False
        self.depth = 0
        self._has_member = False
        self._depth_flags = List[Bool]()

    @always_inline
    def ensure(mut self, n: Int):
        """Make room for `n` more bytes. Cold path when sized correctly."""
        var need = self.pos + n
        if need > len(self.buf):
            var grown = need * 2
            self.buf.resize(unsafe_uninit_length=grown)

    @always_inline
    def _put(mut self, c: UInt8):
        self.buf.unsafe_ptr().unsafe_offset(self.pos)[] = c
        self.pos += 1

    @always_inline
    def _write_byte_unchecked(mut self, c: UInt8):
        self._put(c)

    @always_inline
    def _write_bytes_unchecked(mut self, src: Pointer[UInt8, _], count: Int):
        if count == 0:
            return
        unsafe_memcpy(
            dest=self.buf.unsafe_ptr().unsafe_offset(self.pos),
            src=src,
            count=count,
        )
        self.pos += count

    @always_inline
    def _write_comptime_bytes_unchecked[s: StaticString](mut self):
        """Emit a compile-time constant byte sequence without capacity check.

        Caller MUST have ensured at least `s.byte_length()` bytes of headroom.
        """
        comptime n = s.byte_length()
        comptime if n == 0:
            return
        var dst = self.buf.unsafe_ptr().unsafe_offset(self.pos)
        var src = s.unsafe_ptr()
        comptime if n <= 32:
            comptime full8 = n // 8
            comptime for i in range(full8):
                comptime off = i * 8
                dst.unsafe_store[width=8, alignment=1](
                    off, src.unsafe_load[width=8, alignment=1](off)
                )
            comptime rem8 = n - full8 * 8
            comptime off8 = full8 * 8
            comptime if rem8 >= 4:
                dst.unsafe_store[width=4, alignment=1](
                    off8, src.unsafe_load[width=4, alignment=1](off8)
                )
            comptime rem4 = rem8 - (4 if rem8 >= 4 else 0)
            comptime off4 = off8 + (4 if rem8 >= 4 else 0)
            comptime if rem4 >= 2:
                dst.unsafe_store[width=2, alignment=1](
                    off4, src.unsafe_load[width=2, alignment=1](off4)
                )
            comptime rem2 = rem4 - (2 if rem4 >= 2 else 0)
            comptime off2 = off4 + (2 if rem4 >= 2 else 0)
            comptime if rem2 == 1:
                dst.unsafe_offset(off2)[] = src.unsafe_offset(off2)[]
        else:
            unsafe_memcpy(dest=dst, src=src, count=n)
        self.pos += n

    @always_inline
    def write_byte(mut self, c: UInt8):
        self.ensure(1)
        self._put(c)

    @always_inline
    def write_bytes(mut self, data: Span[UInt8, _]):
        var n = len(data)
        if n == 0:
            return
        self.ensure(n)
        unsafe_memcpy(
            dest=self.buf.unsafe_ptr().unsafe_offset(self.pos),
            src=data.unsafe_ptr(),
            count=n,
        )
        self.pos += n

    @always_inline
    def write_comptime_bytes[s: StaticString](mut self):
        """Emit a compile-time constant byte sequence with unrolled word stores.
        """
        comptime n = s.byte_length()
        comptime if n == 0:
            return
        self.ensure(n)
        self._write_comptime_bytes_unchecked[s]()

    @always_inline
    def write_literal(mut self, s: StaticString):
        self.write_bytes(s.as_bytes())

    def reset(mut self):
        """Rewind to empty, keeping the buffer.

        For a caller serializing many values in a row: the allocation
        is the expensive part and it is already the right size.
        """
        self.pos = 0

    # --- scalars -----------------------------------------------------

    @always_inline
    def _write_null_unchecked(mut self):
        self._write_comptime_bytes_unchecked["null"]()

    @always_inline
    def _write_bool_unchecked(mut self, b: Bool):
        if b:
            self._write_comptime_bytes_unchecked["true"]()
        else:
            self._write_comptime_bytes_unchecked["false"]()

    @always_inline
    def _write_int_unchecked(mut self, v: Int64):
        """Decimal integer without capacity check. Caller ensures >= 21 bytes.
        """
        if v == 0:
            self._put(UInt8(0x30))
            return
        var neg = v < 0
        var mag = (UInt64(0) - UInt64(v)) if neg else UInt64(v)
        self._write_digits_unchecked(mag, neg)

    @always_inline
    def _write_uint_unchecked(mut self, v: UInt64):
        """Unsigned decimal integer without capacity check. Caller ensures >= 20 bytes.
        """
        if v == 0:
            self._put(UInt8(0x30))
            return
        self._write_digits_unchecked(v, False)

    @always_inline
    def _write_digits_unchecked(mut self, mag: UInt64, negative: Bool):
        if mag < 10_000:
            if negative:
                self._put(UInt8(0x2D))
            var v = Int(mag)
            var dst = self.buf.unsafe_ptr().unsafe_offset(self.pos)
            if v < 10:
                dst[] = UInt8(0x30 + v)
                self.pos += 1
            elif v < 100:
                dst.unsafe_store[width=2, alignment=1](0, _digit_pair(v))
                self.pos += 2
            elif v < 1_000:
                var hi = v // 100
                var lo = v - hi * 100
                dst[] = UInt8(0x30 + hi)
                dst.unsafe_store[width=2, alignment=1](1, _digit_pair(lo))
                self.pos += 3
            else:
                var hi = v // 100
                var lo = v - hi * 100
                dst.unsafe_store[width=2, alignment=1](0, _digit_pair(hi))
                dst.unsafe_store[width=2, alignment=1](2, _digit_pair(lo))
                self.pos += 4
            return
        if mag < 100_000_000:
            if negative:
                self._put(UInt8(0x2D))
            var v = Int(mag)
            var dst = self.buf.unsafe_ptr().unsafe_offset(self.pos)
            var hi4 = v // 10_000
            var lo4 = v - hi4 * 10_000
            var c = lo4 // 100
            var d = lo4 - c * 100
            var off: Int
            if hi4 < 10:
                dst[] = UInt8(0x30 + hi4)
                off = 1
            elif hi4 < 100:
                dst.unsafe_store[width=2, alignment=1](0, _digit_pair(hi4))
                off = 2
            elif hi4 < 1_000:
                var a = hi4 // 100
                var b = hi4 - a * 100
                dst[] = UInt8(0x30 + a)
                dst.unsafe_store[width=2, alignment=1](1, _digit_pair(b))
                off = 3
            else:
                var a = hi4 // 100
                var b = hi4 - a * 100
                dst.unsafe_store[width=2, alignment=1](0, _digit_pair(a))
                dst.unsafe_store[width=2, alignment=1](2, _digit_pair(b))
                off = 4
            dst.unsafe_store[width=2, alignment=1](off, _digit_pair(c))
            dst.unsafe_store[width=2, alignment=1](off + 2, _digit_pair(d))
            self.pos += off + 4
            return
        var digits = _int_digits(mag)
        if negative:
            self._put(UInt8(0x2D))
        var dst = self.buf.unsafe_ptr().unsafe_offset(self.pos)
        _write_uint_at(dst, mag, digits)
        self.pos += digits

    @always_inline
    def _write_float_unchecked(mut self, v: Float64):
        """Float without capacity check. Caller ensures >= 40 bytes."""
        if not isfinite(v):
            self._write_null_unchecked()
            return
        self.pos += _format_finite_float(
            self.buf.unsafe_ptr().unsafe_offset(self.pos), v
        )

    @always_inline
    def write_null(mut self):
        self.write_comptime_bytes["null"]()

    @always_inline
    def write_bool(mut self, b: Bool):
        if b:
            self.write_comptime_bytes["true"]()
        else:
            self.write_comptime_bytes["false"]()

    @always_inline
    def write_int(mut self, v: Int64):
        """Decimal integer, written backwards two digits at a time.

        The magnitude is taken in unsigned arithmetic, so
        `Int64.MIN` -- which has no positive counterpart -- needs no
        special case: negating it as `UInt64` gives exactly 2**63.
        """
        if v == 0:
            self.write_byte(UInt8(0x30))
            return
        var neg = v < 0
        var mag = (UInt64(0) - UInt64(v)) if neg else UInt64(v)
        self._write_digits(mag, neg)

    @always_inline
    def write_uint(mut self, v: UInt64):
        """Decimal integer above the signed range.

        JSON puts no upper bound on an integer, so a document may hold
        a value that only fits unsigned. Writing it through the signed
        path would wrap it into a negative number, silently.
        """
        if v == 0:
            self.write_byte(UInt8(0x30))
            return
        self._write_digits(v, False)

    @always_inline
    def _write_digits(mut self, mag: UInt64, negative: Bool):
        if mag < 10_000:
            self.ensure(5)
        elif mag < 100_000_000:
            self.ensure(9)
        else:
            self.ensure(21)
        self._write_digits_unchecked(mag, negative)

    @always_inline
    def write_float(mut self, v: Float64):
        """A float as the shortest decimal that reads back as itself.

        Digits come from `json.dtoa` (Schubfach), written two digits at a
        time directly into `self.buf` with zero stack table copies or
        intermediate digit buffers.

        Layout follows the convention this library already emitted --
        fixed notation while the leading digit sits between 1e-5 and
        1e15, scientific outside that, exponent always signed and at
        least two digits. Integer-valued floats keep a trailing `.0`
        so that a value written as a float reads back as one.

        A non-finite value writes `null`.
        """
        if not isfinite(v):
            self.write_null()
            return
        # 40 bytes covers sign + up to 17 digits + '.' + 16-byte SIMD shift
        # headroom or scientific exponent, so the formatter writes unchecked.
        self.ensure(40)
        self.pos += _format_finite_float(
            self.buf.unsafe_ptr().unsafe_offset(self.pos), v
        )

    @always_inline
    def write_string[
        ascii_only: Bool = False, solidus: Bool = False
    ](mut self, s: String):
        """A quoted, escaped JSON string literal.

        Parameters:
            ascii_only: Escape every code point above U+007F as
                `\\uXXXX`. A character outside the basic plane becomes
                the surrogate pair JSON spells it with.
            solidus: Escape `/` as `\\/`. JSON does not require it, but
                embedding output in a `<script>` element does.

        Both default off and are parameters rather than fields so the
        ordinary path compiles to exactly what it did before they
        existed. Carrying them as `Bool` fields instead measured about
        eight percent on `document@100 serialize` even with every read
        of them removed.
        """
        self.write_string_span[ascii_only, solidus](s.as_bytes())

    @always_inline
    def write_string_span[
        ascii_only: Bool = False, solidus: Bool = False
    ](mut self, b: Span[UInt8, _]):
        """A quoted, escaped JSON string literal in one fused SIMD pass.

        Loads each vector chunk once, checks for quote / backslash /
        control bytes in registers, and stores it straight into the
        output buffer. Only if an escape byte is encountered does it
        rewind and take the cold escape path.
        """
        comptime if ascii_only:
            self._write_string_ascii[solidus](b)
            return
        comptime if solidus:
            self._write_string_escaped[True](b)
            return
        var n = len(b)
        self.ensure(n + 2)
        var start_pos = self.pos
        var base = self.buf.unsafe_ptr().unsafe_offset(start_pos)
        base[] = _QUOTE
        var dst = base.unsafe_offset(1)
        var src = b.unsafe_ptr()

        if n < 16:
            if n >= 8:
                var c0 = src.unsafe_load[width=8, alignment=1](0)
                var c1 = src.unsafe_load[width=8, alignment=1](n - 8)
                var q8 = SIMD[DType.uint8, 8](_QUOTE)
                var bs8 = SIMD[DType.uint8, 8](_BACKSLASH)
                var sp8 = SIMD[DType.uint8, 8](_SPACE)
                var h0 = c0.eq(q8) | c0.eq(bs8) | c0.lt(sp8)
                var h1 = c1.eq(q8) | c1.eq(bs8) | c1.lt(sp8)
                if Int(pack_bits(h0 | h1)) != 0:
                    self._write_string_escaped[False](b)
                    return
                dst.unsafe_store[width=8, alignment=1](0, c0)
                dst.unsafe_store[width=8, alignment=1](n - 8, c1)
                dst.unsafe_offset(n)[] = _QUOTE
                self.pos = start_pos + n + 2
                return
            if n >= 4:
                var c0 = src.unsafe_load[width=4, alignment=1](0)
                var c1 = src.unsafe_load[width=4, alignment=1](n - 4)
                var q4 = SIMD[DType.uint8, 4](_QUOTE)
                var bs4 = SIMD[DType.uint8, 4](_BACKSLASH)
                var sp4 = SIMD[DType.uint8, 4](_SPACE)
                var h0 = c0.eq(q4) | c0.eq(bs4) | c0.lt(sp4)
                var h1 = c1.eq(q4) | c1.eq(bs4) | c1.lt(sp4)
                if Int(pack_bits(h0 | h1)) != 0:
                    self._write_string_escaped[False](b)
                    return
                dst.unsafe_store[width=4, alignment=1](0, c0)
                dst.unsafe_store[width=4, alignment=1](n - 4, c1)
                dst.unsafe_offset(n)[] = _QUOTE
                self.pos = start_pos + n + 2
                return
            for i in range(n):
                var c = src.unsafe_offset(i)[]
                if c == _QUOTE or c == _BACKSLASH or c < _SPACE:
                    self._write_string_escaped[False](b)
                    return
                dst.unsafe_offset(i)[] = c
            dst.unsafe_offset(n)[] = _QUOTE
            self.pos = start_pos + n + 2
            return

        var i = 0
        comptime if _SCAN_W > 16:
            if n >= _SCAN_W:
                var q = SIMD[DType.uint8, _SCAN_W](_QUOTE)
                var bs = SIMD[DType.uint8, _SCAN_W](_BACKSLASH)
                var sp = SIMD[DType.uint8, _SCAN_W](_SPACE)
                while i + _SCAN_W <= n:
                    var chunk = src.unsafe_load[width=_SCAN_W, alignment=1](i)
                    var hit = chunk.eq(q) | chunk.eq(bs) | chunk.lt(sp)
                    if Int(pack_bits(hit)) != 0:
                        self._write_string_escaped[False](b)
                        return
                    dst.unsafe_store[width=_SCAN_W, alignment=1](i, chunk)
                    i += _SCAN_W
        var q16 = SIMD[DType.uint8, 16](_QUOTE)
        var bs16 = SIMD[DType.uint8, 16](_BACKSLASH)
        var sp16 = SIMD[DType.uint8, 16](_SPACE)
        while i + 16 <= n:
            var chunk16 = src.unsafe_load[width=16, alignment=1](i)
            var hit16 = chunk16.eq(q16) | chunk16.eq(bs16) | chunk16.lt(sp16)
            if Int(pack_bits(hit16)) != 0:
                self._write_string_escaped[False](b)
                return
            dst.unsafe_store[width=16, alignment=1](i, chunk16)
            i += 16
        if i < n:
            var tail_off = n - 16
            var tail = src.unsafe_load[width=16, alignment=1](tail_off)
            var hit_tail = tail.eq(q16) | tail.eq(bs16) | tail.lt(sp16)
            if Int(pack_bits(hit_tail)) != 0:
                self._write_string_escaped[False](b)
                return
            dst.unsafe_store[width=16, alignment=1](tail_off, tail)
        dst.unsafe_offset(n)[] = _QUOTE
        self.pos = start_pos + n + 2

    def _write_string_escaped[
        solidus: Bool = False
    ](mut self, b: Span[UInt8, _]):
        """Escape path: bulk-copy the clean runs between escapes.

        Worst case is 6 bytes out per byte in, plus the two quotes.
        """
        var n = len(b)
        self.ensure(n * 6 + 2)
        self._put(_QUOTE)
        var ptr = b.unsafe_ptr()
        var i = 0
        var start = 0
        var q = SIMD[DType.uint8, _SCAN_W](_QUOTE)
        var bs = SIMD[DType.uint8, _SCAN_W](_BACKSLASH)
        var sp = SIMD[DType.uint8, _SCAN_W](_SPACE)

        while i + _SCAN_W <= n:
            var chunk = ptr.unsafe_load[width=_SCAN_W](i)
            var hit = chunk.eq(q) | chunk.eq(bs) | chunk.lt(sp)
            comptime if solidus:
                hit |= chunk.eq(SIMD[DType.uint8, _SCAN_W](_SOLIDUS))
            var bits = pack_bits(hit)
            if Int(bits) == 0:
                i += _SCAN_W
                continue
            var m = bits
            while Int(m) != 0:
                var off = Int(count_trailing_zeros(m))
                var at = i + off
                if at > start:
                    self._write_bytes_unchecked(
                        ptr.unsafe_offset(start), at - start
                    )
                self._escape_one_unchecked(ptr.unsafe_offset(at)[])
                start = at + 1
                m &= m - 1
            i += _SCAN_W

        while i < n:
            var c = ptr.unsafe_offset(i)[]
            var escape = c == _QUOTE or c == _BACKSLASH or c < _SPACE
            comptime if solidus:
                escape = escape or c == _SOLIDUS
            if escape:
                if i > start:
                    self._write_bytes_unchecked(
                        ptr.unsafe_offset(start), i - start
                    )
                self._escape_one_unchecked(c)
                start = i + 1
            i += 1

        if start < n:
            self._write_bytes_unchecked(ptr.unsafe_offset(start), n - start)
        self._put(_QUOTE)

    def _write_string_ascii[solidus: Bool = False](mut self, b: Span[UInt8, _]):
        """Escape path that leaves nothing above U+007F in the output.

        Decoding happens here rather than reusing the byte masks the
        other paths use, because a `\\uXXXX` escape names a code point,
        not a byte. Escaping each UTF-8 byte separately is what the
        previous post-pass did, and it turned `e` with an acute accent
        into two Latin-1 escapes that read back as mojibake. A
        character outside the basic plane needs the surrogate pair.
        """
        var n = len(b)
        # Six bytes out per byte in covers `\\uXXXX` for an ASCII byte,
        # and a multi-byte sequence only ever shrinks against that.
        self.ensure(n * 6 + 2)
        self._put(_QUOTE)
        var i = 0
        while i < n:
            var c = b[i]
            if c < 0x80:
                var escape = c == _QUOTE or c == _BACKSLASH or c < _SPACE
                comptime if solidus:
                    escape = escape or c == _SOLIDUS
                if escape:
                    self._escape_one_unchecked(c)
                else:
                    self._put(c)
                i += 1
                continue

            var code: Int
            var width: Int
            if c >= 0xF0 and i + 3 < n:
                code = (
                    ((Int(c) & 0x07) << 18)
                    | ((Int(b[i + 1]) & 0x3F) << 12)
                    | ((Int(b[i + 2]) & 0x3F) << 6)
                    | (Int(b[i + 3]) & 0x3F)
                )
                width = 4
            elif c >= 0xE0 and i + 2 < n:
                code = (
                    ((Int(c) & 0x0F) << 12)
                    | ((Int(b[i + 1]) & 0x3F) << 6)
                    | (Int(b[i + 2]) & 0x3F)
                )
                width = 3
            elif c >= 0xC0 and i + 1 < n:
                code = ((Int(c) & 0x1F) << 6) | (Int(b[i + 1]) & 0x3F)
                width = 2
            else:
                # A byte that cannot begin a sequence, or one the span
                # ends in the middle of. The replacement character is
                # the only output that stays valid JSON.
                code = 0xFFFD
                width = 1

            if code >= 0x10000:
                var rest = code - 0x10000
                self._put_unicode_escape_unchecked(0xD800 + (rest >> 10))
                self._put_unicode_escape_unchecked(0xDC00 + (rest & 0x3FF))
            else:
                self._put_unicode_escape_unchecked(code)
            i += width
        self._put(_QUOTE)

    @always_inline
    def _put_unicode_escape_unchecked(mut self, code: Int):
        """One `\\uXXXX` escape without capacity check. Caller ensures >= 6 bytes.
        """
        self._put(_BACKSLASH)
        self._put(UInt8(0x75))  # u
        self._put(_HEX[(code >> 12) & 0xF])
        self._put(_HEX[(code >> 8) & 0xF])
        self._put(_HEX[(code >> 4) & 0xF])
        self._put(_HEX[code & 0xF])

    def _put_unicode_escape(mut self, code: Int):
        """One `\\uXXXX` escape for a code point below U+10000."""
        self.ensure(6)
        self._put_unicode_escape_unchecked(code)

    @always_inline
    def _escape_one_unchecked(mut self, c: UInt8):
        """Emit the escape sequence without capacity check. Caller ensures >= 6 bytes.
        """
        if c == _QUOTE:
            self._put(_BACKSLASH)
            self._put(_QUOTE)
        elif c == _SOLIDUS:
            self._put(_BACKSLASH)
            self._put(_SOLIDUS)
        elif c == _BACKSLASH:
            self._put(_BACKSLASH)
            self._put(_BACKSLASH)
        elif c == UInt8(0x0A):
            self._put(_BACKSLASH)
            self._put(UInt8(0x6E))  # n
        elif c == UInt8(0x0D):
            self._put(_BACKSLASH)
            self._put(UInt8(0x72))  # r
        elif c == UInt8(0x09):
            self._put(_BACKSLASH)
            self._put(UInt8(0x74))  # t
        elif c == UInt8(0x08):
            self._put(_BACKSLASH)
            self._put(UInt8(0x62))  # b
        elif c == UInt8(0x0C):
            self._put(_BACKSLASH)
            self._put(UInt8(0x66))  # f
        else:
            # Remaining C0 controls: six-character hex escape.
            self._put(_BACKSLASH)
            self._put(UInt8(0x75))  # u
            self._put(UInt8(0x30))
            self._put(UInt8(0x30))
            self._put(_HEX[Int(c) >> 4])
            self._put(_HEX[Int(c) & 0xF])

    def _escape_one(mut self, c: UInt8):
        """Emit the escape sequence for one byte that needs it."""
        self.ensure(6)
        self._escape_one_unchecked(c)

    # --- structure ---------------------------------------------------
    #
    # The comma bookkeeping lives here so callers cannot get it wrong,
    # which is the single most common hand-rolled-serializer bug.

    def _sep(mut self):
        if self._has_member:
            self.write_byte(UInt8(0x2C))
        self._has_member = True

    def begin_object(mut self):
        self._sep()
        self._depth_flags.append(self._has_member)
        self._has_member = False
        self.write_byte(UInt8(0x7B))

    def end_object(mut self):
        self.write_byte(UInt8(0x7D))
        self._has_member = (
            self._depth_flags.pop() if len(self._depth_flags) > 0 else True
        )

    def begin_array(mut self):
        self._sep()
        self._depth_flags.append(self._has_member)
        self._has_member = False
        self.write_byte(UInt8(0x5B))

    def end_array(mut self):
        self.write_byte(UInt8(0x5D))
        self._has_member = (
            self._depth_flags.pop() if len(self._depth_flags) > 0 else True
        )

    def key(mut self, k: String):
        """An object key plus its colon."""
        if self._has_member:
            self.write_byte(UInt8(0x2C))
        self._has_member = True
        self.write_string(k)
        self.write_byte(UInt8(0x3A))
        # A key is not itself a member for separator purposes; the value
        # that follows must not emit a comma before itself.
        self._has_member = False

    def value_written(mut self):
        """Mark that a value completed, so the next member emits a comma."""
        self._has_member = True

    # --- values in a container ---------------------------------------
    #
    # These are the ones callers should reach for: they handle the
    # separator, so a container body is a flat sequence of calls.

    def item_null(mut self):
        self._sep()
        self.write_null()

    def item_bool(mut self, b: Bool):
        self._sep()
        self.write_bool(b)

    def item_int(mut self, v: Int64):
        self._sep()
        self.write_int(v)

    def item_float(mut self, v: Float64):
        self._sep()
        self.write_float(v)

    def item_string(mut self, s: String):
        self._sep()
        self.write_string(s)

    # --- structural helpers for the tree walkers ---------------------
    #
    # `dumps` compact and `dumps(indent=...)` differ only in whitespace,
    # so both walkers call these and neither knows which mode it is in.
    # Pretty output used to be produced by serializing the whole document
    # compactly and then re-scanning the result byte-at-a-time.

    @always_inline
    def _newline(mut self):
        var unit = self.indent.byte_length()
        if unit == 0:
            return
        self.ensure(1 + self.depth * unit)
        self._put(UInt8(0x0A))
        var src = self.indent.unsafe_ptr()
        var dest = self.buf.unsafe_ptr()
        for _ in range(self.depth):
            unsafe_memcpy(
                dest=dest.unsafe_offset(self.pos), src=src, count=unit
            )
            self.pos += unit

    @always_inline
    def open_container(mut self, brace: UInt8):
        self.write_byte(brace)
        if self.pretty:
            self.depth += 1

    @always_inline
    def close_container(mut self, brace: UInt8, empty: Bool):
        if self.pretty:
            self.depth -= 1
            if not empty:
                self._newline()
        self.write_byte(brace)

    @always_inline
    def next_child(mut self, first: Bool):
        """Separator before a container child.

        The compact case -- every child of every container, in the
        overwhelmingly common configuration -- is one comma and one
        correctly predicted branch. It used to call into the newline
        helper regardless, which read the indent string's length per
        child before deciding to do nothing.
        """
        if not first:
            self.write_byte(UInt8(0x2C))
        if self.pretty:
            self._newline()

    @always_inline
    def colon(mut self):
        self.write_byte(UInt8(0x3A))
        if self.pretty:
            self.write_byte(UInt8(0x20))

    # --- finishing ---------------------------------------------------

    def finish(deinit self) -> List[UInt8]:
        """The written bytes. Moves the buffer out; no copy."""
        if self.pos < len(self.buf):
            self.buf.resize(unsafe_uninit_length=self.pos)
        return self.buf^

    def finish_string(deinit self) -> String:
        """The written bytes as a `String`."""
        if self.pos < len(self.buf):
            self.buf.resize(unsafe_uninit_length=self.pos)
        return String(unsafe_from_utf8=self.buf)
