# SIMD stage 1: structural-index builder, branchless 64-byte path.
#
# This is the SIMD counterpart of `stage1_scalar.parse_structural_scalar`.
# Each 64-byte chunk is processed with branchless 64-bit bit-twiddling
# instead of a per-marker scalar escape / in-string state machine:
#
#   1. Two PSHUFB-style nibble lookups classify every byte into one of
#      `"`, `\`, `{ } [ ] : ,`, whitespace (` `, `\t`, `\n`, `\r`), or
#      non-marker.
#   2. `pack_bits` turns the per-byte category bools into uint64 bitmaps
#      (struct, quote, bslash, and in fused mode whitespace).
#   3. `find_escape_mask64` computes which bytes are escaped from the
#      backslash mask alone.
#   4. `prefix_xor64` (hardware PCLMULQDQ on AVX2+ x86_64, portable
#      six-shift fallback elsewhere) computes the in-string mask.
#   5. Final per-chunk emit mask is flattened with an 8-wide unrolled
#      `flatten_bits` loop writing directly via raw pointer into a
#      pre-sized `List[UInt32]`, checking capacity at most once per
#      64-byte chunk.
#
# Two entry points share this implementation via `comptime fused: Bool`:
#   * `parse_structural_simd(input)` (`fused=False`): emits pure byte
#     offsets identical to `stage1_scalar.parse_structural_scalar`
#     (enforced by `tests/test_stage1_equivalence.mojo`).
#   * `parse_structural_simd_fused(bytes)` (`fused=True`): used by the
#     default CPU DOM parser. In the same single 64-byte SIMD pass it:
#       - emits pseudo-structural primitive starts so stage 2 never
#         calls `_skip_ws`,
#       - checks unescaped control bytes `< 0x20` inside strings,
#       - validates UTF-8 across the document (Keiser-Lemire SIMD with a
#         1-cycle fast skip on pure-ASCII chunks),
#       - stamps bit 31 (`POS_HAS_ESCAPE`) on opening quotes whose string
#         body contains a backslash (when `n < 2^31`) so stage 2 skips
#         `scan_string_body` completely on clean strings and keys.

from std.bit import count_trailing_zeros, pop_count
from std.collections import List
from std.memory.unsafe import pack_bits

from .simd_clmul import prefix_xor64, find_escape_mask64
from .stage1_scalar import StructuralIndex, POS_HAS_ESCAPE


# ---------------------------------------------------------------------------
# SIMD parameters & 7-bit collision-free nibble classifier
# ---------------------------------------------------------------------------

comptime SIMD_WIDTH: Int = 64
"""Bytes processed per SIMD iteration. 64 lets us pack each per-chunk
classifier output into a single uint64, which is exactly the width
both prefix-XOR and the escape-scanner work on natively."""

# Category-bit masks (collision-free across all 256 byte values):
#   bit 0 (0x01): `"` (0x22)
#   bit 1 (0x02): `\` (0x5C)
#   bit 2 (0x04): `[` `]` `{` `}` (0x5B, 0x5D, 0x7B, 0x7D)
#   bit 3 (0x08): `,` (0x2C)
#   bit 4 (0x10): `:` (0x3A)
#   bit 5 (0x20): `\t` `\n` `\r` (0x09, 0x0A, 0x0D)
#   bit 6 (0x40): ` ` (0x20)
comptime _CAT_QUOTE: UInt8 = 0x01
comptime _CAT_BSLASH: UInt8 = 0x02
comptime _CAT_STRUCT_MASK: UInt8 = 0x1C
comptime _CAT_WS_MASK: UInt8 = 0x60


@always_inline
def _classify_chunk[
    W: SIMDLength
](chunk: SIMD[DType.uint8, W]) -> SIMD[DType.uint8, W]:
    """Two-PSHUFB nibble-lookup classifier for structurals, quotes,
    backslashes, and JSON whitespace."""
    comptime _LOW_TABLE = SIMD[DType.uint8, 16](
        # 0     1     2     3     4     5     6     7
        0x40,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        # 8     9     A     B     C     D     E     F
        0x00,
        0x20,
        0x30,
        0x04,
        0x0A,
        0x24,
        0x00,
        0x00,
    )
    comptime _HIGH_TABLE = SIMD[DType.uint8, 16](
        # 0     1     2     3     4     5     6     7
        0x20,
        0x00,
        0x49,
        0x10,
        0x00,
        0x06,
        0x00,
        0x04,
        # 8     9     A     B     C     D     E     F
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
    )

    var low_nibble = chunk & 0x0F
    var high_nibble = chunk >> 4
    var lo_lookup = _LOW_TABLE._dynamic_shuffle(low_nibble)
    var hi_lookup = _HIGH_TABLE._dynamic_shuffle(high_nibble)
    return lo_lookup & hi_lookup


# ---------------------------------------------------------------------------
# Keiser-Lemire 64-byte SIMD UTF-8 validator
# ---------------------------------------------------------------------------


@no_inline
def _utf8_check_64(
    chunk: SIMD[DType.uint8, 64], p61: UInt8, p62: UInt8, p63: UInt8
) -> UInt8:
    """Validate one 64-byte block against RFC 3629 UTF-8 rules using the
    Keiser-Lemire lookup4 algorithm. Returns 0 if valid, 1 if invalid.

    `p61`, `p62`, `p63` are the last three bytes of the preceding block
    (or zeros at start of input).
    """
    var prev1 = chunk.shift_right[1]()
    prev1[0] = p63
    var prev2 = chunk.shift_right[2]()
    prev2[0] = p62
    prev2[1] = p63
    var prev3 = chunk.shift_right[3]()
    prev3[0] = p61
    prev3[1] = p62
    prev3[2] = p63

    comptime _B1_HI = SIMD[DType.uint8, 16](
        0x02,
        0x02,
        0x02,
        0x02,
        0x02,
        0x02,
        0x02,
        0x02,
        0x80,
        0x80,
        0x80,
        0x80,
        0x21,
        0x01,
        0x15,
        0x49,
    )
    comptime _B1_LO = SIMD[DType.uint8, 16](
        0xE7,
        0xA3,
        0x83,
        0x83,
        0x8B,
        0xCB,
        0xCB,
        0xCB,
        0xCB,
        0xCB,
        0xCB,
        0xCB,
        0xCB,
        0xDB,
        0xCB,
        0xCB,
    )
    comptime _B2_HI = SIMD[DType.uint8, 16](
        0x01,
        0x01,
        0x01,
        0x01,
        0x01,
        0x01,
        0x01,
        0x01,
        0xE6,
        0xAE,
        0xBA,
        0xBA,
        0x01,
        0x01,
        0x01,
        0x01,
    )

    var sc = (
        _B1_HI._dynamic_shuffle(prev1 >> 4)
        & _B1_LO._dynamic_shuffle(prev1 & 0x0F)
        & _B2_HI._dynamic_shuffle(chunk >> 4)
    )
    var is_34 = (prev2.ge(UInt8(0xE0)) | prev3.ge(UInt8(0xF0))).select(
        UInt8(0x80), UInt8(0)
    )
    var err = sc ^ is_34
    return UInt8(1) if err.ne(UInt8(0)).reduce_or() else UInt8(0)


@no_inline
def _utf8_check_64_state(
    chunk: SIMD[DType.uint8, 64], mut utf8_state: UInt32, mut utf8_err: UInt8
):
    """Cold path for non-ASCII 64-byte chunks: runs Keiser-Lemire validation
    and updates the packed `utf8_state` (`p61 | p62<<8 | p63<<16 | inc<<24`)."""
    var p61 = UInt8(utf8_state & 0xFF)
    var p62 = UInt8((utf8_state >> 8) & 0xFF)
    var p63 = UInt8((utf8_state >> 16) & 0xFF)
    utf8_err |= _utf8_check_64(chunk, p61, p62, p63)
    var n61 = chunk[61]
    var n62 = chunk[62]
    var n63 = chunk[63]
    var inc = UInt32(
        n63 >= UInt8(0xC0) or n62 >= UInt8(0xE0) or n61 >= UInt8(0xF0)
    )
    utf8_state = (
        UInt32(n61) | (UInt32(n62) << 8) | (UInt32(n63) << 16) | (inc << 24)
    )


# ---------------------------------------------------------------------------
# Unrolled raw-pointer bit flattening (simdjson technique)
# ---------------------------------------------------------------------------


@always_inline
def _flatten_bits[
    o: MutOrigin
](mask: UInt64, base: UInt32, out_ptr: Pointer[UInt32, o], mut out_len: Int,):
    """Extract set bit positions from `mask` into `out_ptr[out_len..]`.

    Caller MUST ensure `out_len + 64 <= capacity` so unconditional 4-wide
    writes never touch out-of-bounds memory. Advances `out_len` by exact
    `pop_count(mask)`.
    """
    if mask == 0:
        return
    var cnt = Int(pop_count(mask))
    var next_len = out_len + cnt
    var m = mask
    var off = out_len
    while True:
        out_ptr[unsafe_offset=off + 0] = base + UInt32(count_trailing_zeros(m))
        m &= m - 1
        out_ptr[unsafe_offset=off + 1] = base + UInt32(count_trailing_zeros(m))
        m &= m - 1
        out_ptr[unsafe_offset=off + 2] = base + UInt32(count_trailing_zeros(m))
        m &= m - 1
        out_ptr[unsafe_offset=off + 3] = base + UInt32(count_trailing_zeros(m))
        m &= m - 1
        if m == 0:
            break
        off += 4
    out_len = next_len


@no_inline
def _stamp_escape_flags[
    o: MutOrigin
](
    bslash_in_str: UInt64,
    unescaped_quotes: UInt64,
    emit_mask: UInt64,
    prev_in_string: UInt64,
    chunk_start_out_len: Int,
    out_ptr: Pointer[UInt32, o],
):
    """Stamp `POS_HAS_ESCAPE` (bit 31) onto every opening-quote entry in
    `out_ptr` whose string body contains a backslash in this chunk.

    Cold path: only called when `(bslash_mask & in_string_mask) != 0`.
    """
    var b_in_str = bslash_in_str
    var q = unescaped_quotes
    if prev_in_string != 0:
        if q == 0:
            out_ptr[unsafe_offset=chunk_start_out_len - 1] |= POS_HAS_ESCAPE
            return
        var close_bit = count_trailing_zeros(q)
        var before_close = (UInt64(1) << close_bit) - 1
        if (b_in_str & before_close) != 0:
            out_ptr[unsafe_offset=chunk_start_out_len - 1] |= POS_HAS_ESCAPE
        q &= q - 1
        b_in_str &= ~before_close

    while b_in_str != 0 and q != 0:
        var open_bit = count_trailing_zeros(q)
        q &= q - 1
        var open_mask_below = (UInt64(1) << open_bit) - 1
        var span_mask: UInt64
        if q != 0:
            var close_bit = count_trailing_zeros(q)
            q &= q - 1
            var close_mask_below = (UInt64(1) << close_bit) - 1
            span_mask = close_mask_below ^ open_mask_below
        else:
            span_mask = ~open_mask_below
        if (b_in_str & span_mask) != 0:
            var open_idx = chunk_start_out_len + Int(
                pop_count(emit_mask & open_mask_below)
            )
            out_ptr[unsafe_offset=open_idx] |= POS_HAS_ESCAPE
            b_in_str &= ~span_mask


# ---------------------------------------------------------------------------
# Core SIMD Stage 1 implementation (shared by pure and fused entry points)
# ---------------------------------------------------------------------------


def _parse_structural_simd_impl[
    fused: Bool
](bytes: Span[UInt8, _]) -> StructuralIndex:
    var n = len(bytes)
    var ptr = bytes.unsafe_ptr()

    # In fused mode, skip an optional UTF-8 BOM (0xEF 0xBB 0xBF) up front.
    # Those three bytes are valid UTF-8 (U+FEFF) and ignored per RFC 8259
    # section 8.1 / existing stage 2 behaviour.
    var i = 0
    comptime if fused:
        if (
            n >= 3
            and ptr[unsafe_offset=0] == UInt8(0xEF)
            and ptr[unsafe_offset=1] == UInt8(0xBB)
            and ptr[unsafe_offset=2] == UInt8(0xBF)
        ):
            i = 3

    var can_flag_escapes = fused and (n < (1 << 31))

    # Pre-size uninitialized buffer so `_flatten_bits` writes directly via
    # raw pointer with at most one capacity check per 64-byte chunk.
    var out_cap = max((n // 6) + 64, 128)
    var index = StructuralIndex()
    index.positions = List[UInt32](unsafe_uninit_length=out_cap)
    var out_ptr = index.positions.unsafe_ptr()
    var out_len = 0

    # Cross-chunk carries.
    var prev_in_string: UInt64 = 0
    var prev_escape: UInt64 = 0
    var prev_scalar: UInt64 = 0

    # Fused validation accumulators (eliminated at compile time when !fused).
    var ctrl_in_str: UInt64 = 0
    var utf8_err: UInt8 = 0
    var utf8_state: UInt32 = 0

    while i + SIMD_WIDTH <= n:
        var chunk = ptr.unsafe_load[width=SIMD_WIDTH](i)

        # --- Fused UTF-8 validation (pure-ASCII fast skip) ----------------
        comptime if fused:
            if chunk.ge(UInt8(0x80)).reduce_or():
                _utf8_check_64_state(chunk, utf8_state, utf8_err)
            elif utf8_state != 0:
                if (utf8_state >> 24) != 0:
                    utf8_err = 1
                utf8_state = 0

        # --- Classify ----------------------------------------------------
        comptime W = SIMD[DType.uint8, SIMD_WIDTH]
        var classified = _classify_chunk(chunk)

        var struct_mask = pack_bits[dtype=DType.uint64](
            (classified & W(_CAT_STRUCT_MASK)).ne(W(0))
        )
        var quote_mask = pack_bits[dtype=DType.uint64](
            (classified & W(_CAT_QUOTE)).ne(W(0))
        )
        var bslash_mask = pack_bits[dtype=DType.uint64](
            (classified & W(_CAT_BSLASH)).ne(W(0))
        )

        # Fast path A: inside a long string with no quotes or backslashes.
        if (
            quote_mask == 0
            and bslash_mask == 0
            and prev_in_string != 0
            and prev_escape == 0
        ):
            comptime if fused:
                ctrl_in_str |= pack_bits[dtype=DType.uint64](chunk.lt(W(0x20)))
                prev_scalar = 0
            i += SIMD_WIDTH
            continue

        # Fast path B: outside any string with no quotes or backslashes.
        if (
            quote_mask == 0
            and bslash_mask == 0
            and prev_in_string == 0
            and prev_escape == 0
        ):
            var emit_b: UInt64
            comptime if fused:
                var ws_mask = pack_bits[dtype=DType.uint64](
                    (classified & W(_CAT_WS_MASK)).ne(W(0))
                )
                var scalar_mask = ~(struct_mask | ws_mask)
                var pseudo_b = scalar_mask & ~((scalar_mask << 1) | prev_scalar)
                prev_scalar = scalar_mask >> 63
                emit_b = struct_mask | pseudo_b
            else:
                emit_b = struct_mask

            if emit_b != 0:
                if out_len + 64 > out_cap:
                    var new_cap = out_cap * 2 + 64
                    index.positions.resize(unsafe_uninit_length=new_cap)
                    out_ptr = index.positions.unsafe_ptr()
                    out_cap = new_cap
                _flatten_bits(emit_b, UInt32(i), out_ptr, out_len)
            i += SIMD_WIDTH
            continue

        # --- Branchless escape / in-string ------------------------------
        var escape_mask = find_escape_mask64(bslash_mask, prev_escape)
        var unescaped_quotes = quote_mask & ~escape_mask
        var in_string_mask = prefix_xor64(unescaped_quotes) ^ prev_in_string

        var emit_mask: UInt64
        comptime if fused:
            var ctrl_mask = pack_bits[dtype=DType.uint64](chunk.lt(W(0x20)))
            ctrl_in_str |= ctrl_mask & in_string_mask

            var ws_mask = pack_bits[dtype=DType.uint64](
                (classified & W(_CAT_WS_MASK)).ne(W(0))
            )
            var non_scalar = (
                struct_mask | ws_mask | in_string_mask | unescaped_quotes
            )
            var scalar_mask = ~non_scalar
            var pseudo = scalar_mask & ~((scalar_mask << 1) | prev_scalar)
            prev_scalar = scalar_mask >> 63
            emit_mask = (
                (struct_mask & ~in_string_mask) | unescaped_quotes | pseudo
            )
        else:
            emit_mask = (struct_mask & ~in_string_mask) | unescaped_quotes

        # Ensure space once for up to 64 positions before flattening.
        var chunk_start_out_len = out_len
        if emit_mask != 0:
            if out_len + 64 > out_cap:
                var new_cap = out_cap * 2 + 64
                index.positions.resize(unsafe_uninit_length=new_cap)
                out_ptr = index.positions.unsafe_ptr()
                out_cap = new_cap
            _flatten_bits(emit_mask, UInt32(i), out_ptr, out_len)

        comptime if fused:
            var bslash_in_str = bslash_mask & in_string_mask
            if bslash_in_str != 0 and can_flag_escapes:
                _stamp_escape_flags(
                    bslash_in_str,
                    unescaped_quotes,
                    emit_mask,
                    prev_in_string,
                    chunk_start_out_len,
                    out_ptr,
                )

        # Carry update for next chunk.
        prev_in_string = ~UInt64(0) if (in_string_mask >> UInt64(63)) & UInt64(
            1
        ) else UInt64(0)
        i += SIMD_WIDTH

    # --- Fused UTF-8 validation on tail (< 64 bytes) --------------------
    comptime if fused:
        var rem = n - i
        if rem == 0:
            if (utf8_state >> 24) != 0:
                utf8_err = 1
        else:
            var tail_vec = SIMD[DType.uint8, 64](0)
            for k in range(rem):
                tail_vec[k] = ptr[unsafe_offset=i + k]
            if tail_vec.ge(UInt8(0x80)).reduce_or() or (utf8_state >> 24) != 0:
                _utf8_check_64_state(tail_vec, utf8_state, utf8_err)

    # Ensure tail has room for at most 63 positions.
    if out_len + 64 > out_cap:
        var new_cap = out_len + 64
        index.positions.resize(unsafe_uninit_length=new_cap)
        out_ptr = index.positions.unsafe_ptr()

    # --- Scalar tail (< 64 bytes) ---------------------------------------
    var in_string = prev_in_string != 0
    var escaped = prev_escape != 0
    var prev_was_scalar = prev_scalar != 0

    while i < n:
        var c = ptr[unsafe_offset=i]
        comptime if fused:
            if in_string and c < UInt8(0x20):
                ctrl_in_str |= 1
        if escaped:
            escaped = False
            comptime if fused:
                if in_string:
                    prev_was_scalar = False
            i += 1
            continue
        if in_string:
            comptime if fused:
                prev_was_scalar = False
            if c == UInt8(ord("\\")):
                comptime if fused:
                    if can_flag_escapes:
                        out_ptr[unsafe_offset=out_len - 1] |= POS_HAS_ESCAPE
                escaped = True
                i += 1
                continue
            if c == UInt8(ord('"')):
                out_ptr[unsafe_offset=out_len] = UInt32(i)
                out_len += 1
                in_string = False
                i += 1
                continue
            i += 1
            continue
        if c == UInt8(ord('"')):
            out_ptr[unsafe_offset=out_len] = UInt32(i)
            out_len += 1
            in_string = True
            prev_was_scalar = False
            i += 1
            continue
        if (
            c == UInt8(ord("{"))
            or c == UInt8(ord("}"))
            or c == UInt8(ord("["))
            or c == UInt8(ord("]"))
            or c == UInt8(ord(":"))
            or c == UInt8(ord(","))
        ):
            out_ptr[unsafe_offset=out_len] = UInt32(i)
            out_len += 1
            prev_was_scalar = False
            i += 1
            continue
        comptime if fused:
            if (
                c == UInt8(ord(" "))
                or c == UInt8(ord("\t"))
                or c == UInt8(ord("\n"))
                or c == UInt8(ord("\r"))
            ):
                prev_was_scalar = False
            else:
                if not prev_was_scalar:
                    out_ptr[unsafe_offset=out_len] = UInt32(i)
                    out_len += 1
                prev_was_scalar = True
        i += 1

    index.positions.shrink(out_len)
    comptime if fused:
        index.fused = True
        index.has_control_in_string = ctrl_in_str != 0
        index.has_invalid_utf8 = utf8_err != 0
        index.has_escape_flags = can_flag_escapes
    return index^


def parse_structural_simd(input: String) -> StructuralIndex:
    """Build a structural index using a branchless SIMD scan.

    Output is byte-for-byte identical to
    `stage1_scalar.parse_structural_scalar(input)` -- the equivalence is
    enforced by `tests/test_stage1_equivalence.mojo`, including a
    full-document run against the benchmark corpora.
    """
    return _parse_structural_simd_impl[fused=False](input.as_bytes())


def parse_structural_simd_fused(bytes: Span[UInt8, _]) -> StructuralIndex:
    """Fused SIMD stage 1 for the default CPU DOM parser.

    Builds a structural + pseudo-structural token index while simultaneously
    validating UTF-8, checking for unescaped control characters inside
    strings, and stamping `POS_HAS_ESCAPE` on escaped string opening quotes.
    """
    return _parse_structural_simd_impl[fused=True](bytes)
