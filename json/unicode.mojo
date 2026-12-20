# json - Unicode handling for JSON

from std.bit import count_trailing_zeros
from std.collections import List
from std.memory import unsafe_memcpy
from std.memory.unsafe import pack_bits


def hex_digit_value(c: UInt8) -> Int:
    """Convert a hex digit character to its value.

    Returns -1 if not a valid hex digit.
    """
    if c >= UInt8(ord("0")) and c <= UInt8(ord("9")):
        return Int(c - UInt8(ord("0")))
    if c >= UInt8(ord("a")) and c <= UInt8(ord("f")):
        return Int(c - UInt8(ord("a")) + 10)
    if c >= UInt8(ord("A")) and c <= UInt8(ord("F")):
        return Int(c - UInt8(ord("A")) + 10)
    return -1


def parse_unicode_escape_span(data: Span[UInt8, _], start: Int) -> Int:
    """`parse_unicode_escape` overload that accepts a borrowed byte span.

    Used by the tape stage 2 string emitter so it doesn't have to copy
    the whole input into a `List[UInt8]` per string with escapes.
    """
    if start + 4 > len(data):
        return -1

    var result = 0
    for i in range(4):
        var digit = hex_digit_value(data[start + i])
        if digit < 0:
            return -1
        result = result * 16 + digit

    return result


def is_high_surrogate(code_point: Int) -> Bool:
    """Check if code point is a high surrogate (U+D800 - U+DBFF)."""
    return code_point >= 0xD800 and code_point <= 0xDBFF


def is_low_surrogate(code_point: Int) -> Bool:
    """Check if code point is a low surrogate (U+DC00 - U+DFFF)."""
    return code_point >= 0xDC00 and code_point <= 0xDFFF


def decode_surrogate_pair(high: Int, low: Int) -> Int:
    """Decode a surrogate pair to a full code point.

    Args:
        high: High surrogate (U+D800 - U+DBFF).
        low: Low surrogate (U+DC00 - U+DFFF).

    Returns:
        The full Unicode code point (U+10000 - U+10FFFF).
    """
    return 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)


def encode_utf8(code_point: Int, mut bytes: List[UInt8]):
    """Encode a Unicode code point as UTF-8 bytes.

    Args:
        code_point: Unicode code point (0 - 0x10FFFF).
        bytes: List to append UTF-8 bytes to.
    """
    if code_point < 0x80:
        # 1-byte sequence (ASCII)
        bytes.append(UInt8(code_point))
    elif code_point < 0x800:
        # 2-byte sequence
        bytes.append(UInt8(0xC0 | (code_point >> 6)))
        bytes.append(UInt8(0x80 | (code_point & 0x3F)))
    elif code_point < 0x10000:
        # 3-byte sequence
        bytes.append(UInt8(0xE0 | (code_point >> 12)))
        bytes.append(UInt8(0x80 | ((code_point >> 6) & 0x3F)))
        bytes.append(UInt8(0x80 | (code_point & 0x3F)))
    else:
        # 4-byte sequence
        bytes.append(UInt8(0xF0 | (code_point >> 18)))
        bytes.append(UInt8(0x80 | ((code_point >> 12) & 0x3F)))
        bytes.append(UInt8(0x80 | ((code_point >> 6) & 0x3F)))
        bytes.append(UInt8(0x80 | (code_point & 0x3F)))


def unescape_json_string_span(
    data: Span[UInt8, _], start: Int, end: Int
) -> List[UInt8]:
    """`unescape_json_string` overload that accepts a borrowed byte span.

    Avoids the O(input_size) copy from `List[UInt8]` per string when
    only a tiny slice between the quotes contains escapes. Same
    behaviour as the `List[UInt8]` overload below; defined inline so
    we don't need a generic dispatch helper.
    """
    var result = List[UInt8](capacity=end - start)
    var i = start

    while i < end:
        var c = data[i]

        if c == UInt8(ord("\\")) and i + 1 < end:
            var next = data[i + 1]

            if next == UInt8(ord("n")):
                result.append(0x0A)
                i += 2
            elif next == UInt8(ord("t")):
                result.append(0x09)
                i += 2
            elif next == UInt8(ord("r")):
                result.append(0x0D)
                i += 2
            elif next == UInt8(ord("\\")):
                result.append(0x5C)
                i += 2
            elif next == UInt8(ord('"')):
                result.append(0x22)
                i += 2
            elif next == UInt8(ord("/")):
                result.append(0x2F)
                i += 2
            elif next == UInt8(ord("b")):
                result.append(0x08)
                i += 2
            elif next == UInt8(ord("f")):
                result.append(0x0C)
                i += 2
            elif next == UInt8(ord("u")):
                var code_point = parse_unicode_escape_span(data, i + 2)
                if code_point < 0:
                    result.append(c)
                    i += 1
                    continue

                if is_high_surrogate(code_point):
                    if (
                        i + 10 < end
                        and data[i + 6] == UInt8(ord("\\"))
                        and data[i + 7] == UInt8(ord("u"))
                    ):
                        var low = parse_unicode_escape_span(data, i + 8)
                        if is_low_surrogate(low):
                            code_point = decode_surrogate_pair(code_point, low)
                            i += 12
                            encode_utf8(code_point, result)
                            continue
                    result.append(0xEF)
                    result.append(0xBF)
                    result.append(0xBD)
                    i += 6
                elif is_low_surrogate(code_point):
                    result.append(0xEF)
                    result.append(0xBF)
                    result.append(0xBD)
                    i += 6
                else:
                    encode_utf8(code_point, result)
                    i += 6
            else:
                result.append(c)
                i += 1
        else:
            result.append(c)
            i += 1

    return result^


@always_inline
def _copy_bytes_into(
    src_ptr: Pointer[UInt8, _],
    src_start: Int,
    count: Int,
    mut buf: List[UInt8],
):
    """Bulk-append `count` bytes from `src_ptr[src_start..]` into `buf`."""
    if count <= 0:
        return
    var old_len = len(buf)
    buf.resize(unsafe_uninit_length=old_len + count)
    unsafe_memcpy(
        dest=buf.unsafe_ptr().unsafe_offset(old_len),
        src=src_ptr.unsafe_offset(src_start),
        count=count,
    )


def validate_and_unescape_into(
    data: Span[UInt8, _],
    start: Int,
    end: Int,
    mut buf: List[UInt8],
    ijson: Bool,
    mut err_pos: Int,
) -> UInt8:
    """Single-pass escape validator + UTF-8 unescaper writing into `buf`.

    Bulk-copies clean runs between backslashes using 16-byte SIMD scanning
    and `unsafe_memcpy`, validating and decoding every escape in place.
    On failure, restores `buf` to its entry length, sets `err_pos`, and
    returns one of the `ESC_*` codes (1=trailing backslash, 2=bad char,
    3=bad hex, 4=lone surrogate). Returns 0 (`ESC_OK`) on success.
    """
    var base_len = len(buf)
    var ptr = data.unsafe_ptr()
    var j = start
    var run_start = start

    while j < end:
        # 16-byte SIMD scan for next backslash.
        while j + 16 <= end:
            var chunk = ptr.unsafe_load[width=16](j)
            var bmask = pack_bits[dtype=DType.uint16](
                chunk.eq(SIMD[DType.uint8, 16](UInt8(ord("\\"))))
            )
            if bmask != 0:
                j += Int(count_trailing_zeros(bmask))
                break
            j += 16
        else:
            while j < end and ptr[unsafe_offset=j] != UInt8(ord("\\")):
                j += 1

        if j >= end:
            break

        # Flush clean bytes before this backslash.
        if j > run_start:
            _copy_bytes_into(ptr, run_start, j - run_start, buf)

        err_pos = j
        if j + 1 >= end:
            buf.shrink(base_len)
            return 1  # ESC_TRAILING_BACKSLASH

        var esc = ptr[unsafe_offset=j + 1]
        if esc == UInt8(ord('"')):
            buf.append(0x22)
            j += 2
        elif esc == UInt8(ord("\\")):
            buf.append(0x5C)
            j += 2
        elif esc == UInt8(ord("/")):
            buf.append(0x2F)
            j += 2
        elif esc == UInt8(ord("n")):
            buf.append(0x0A)
            j += 2
        elif esc == UInt8(ord("r")):
            buf.append(0x0D)
            j += 2
        elif esc == UInt8(ord("t")):
            buf.append(0x09)
            j += 2
        elif esc == UInt8(ord("b")):
            buf.append(0x08)
            j += 2
        elif esc == UInt8(ord("f")):
            buf.append(0x0C)
            j += 2
        elif esc == UInt8(ord("u")):
            if j + 6 > end:
                buf.shrink(base_len)
                return 3  # ESC_BAD_HEX
            var d0 = hex_digit_value(ptr[unsafe_offset=j + 2])
            var d1 = hex_digit_value(ptr[unsafe_offset=j + 3])
            var d2 = hex_digit_value(ptr[unsafe_offset=j + 4])
            var d3 = hex_digit_value(ptr[unsafe_offset=j + 5])
            if (d0 | d1 | d2 | d3) < 0:
                buf.shrink(base_len)
                return 3  # ESC_BAD_HEX
            var code = (d0 << 12) | (d1 << 8) | (d2 << 4) | d3
            j += 6
            if is_low_surrogate(code):
                if ijson:
                    buf.shrink(base_len)
                    return 4  # ESC_LONE_SURROGATE
                buf.append(0xEF)
                buf.append(0xBF)
                buf.append(0xBD)
            elif is_high_surrogate(code):
                if (
                    j + 6 <= end
                    and ptr[unsafe_offset=j] == UInt8(ord("\\"))
                    and ptr[unsafe_offset=j + 1] == UInt8(ord("u"))
                ):
                    var l0 = hex_digit_value(ptr[unsafe_offset=j + 2])
                    var l1 = hex_digit_value(ptr[unsafe_offset=j + 3])
                    var l2 = hex_digit_value(ptr[unsafe_offset=j + 4])
                    var l3 = hex_digit_value(ptr[unsafe_offset=j + 5])
                    if (l0 | l1 | l2 | l3) < 0:
                        buf.shrink(base_len)
                        return 3  # ESC_BAD_HEX
                    var low = (l0 << 12) | (l1 << 8) | (l2 << 4) | l3
                    if is_low_surrogate(low):
                        encode_utf8(decode_surrogate_pair(code, low), buf)
                        j += 6
                    else:
                        if ijson:
                            buf.shrink(base_len)
                            return 4  # ESC_LONE_SURROGATE
                        buf.append(0xEF)
                        buf.append(0xBF)
                        buf.append(0xBD)
                else:
                    if ijson:
                        buf.shrink(base_len)
                        return 4  # ESC_LONE_SURROGATE
                    buf.append(0xEF)
                    buf.append(0xBF)
                    buf.append(0xBD)
            else:
                encode_utf8(code, buf)
        else:
            buf.shrink(base_len)
            return 2  # ESC_BAD_CHAR
        run_start = j

    if end > run_start:
        _copy_bytes_into(ptr, run_start, end - run_start, buf)
    return 0  # ESC_OK
