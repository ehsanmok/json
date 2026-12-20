# Stage 2: walk a `StructuralIndex` and emit a tape-backed `Document`.
#
# Stage 1 -- either `stage1_scalar.parse_structural_scalar` or
# `stage1.parse_structural_simd` -- produces an ordered list of byte
# offsets into the input, one per structural character (plus quote
# boundaries). Stage 2 walks that list left-to-right and emits tape
# entries into a `Document` without ever re-scanning the byte stream
# for structure.
#
# Decoupling stage 1 from value construction means a different
# structural scanner (e.g. the GPU pipeline) can drop in without
# touching this module. Children are always written before parents
# so a parent's `child_start_idx` payload points backwards into a
# contiguous run of header entries; the root is the last entry,
# which is what `Document.root()` assumes.
#
# The walker is iterative: `parse_into_document` maintains an
# explicit `List[_Frame]` work stack instead of recursing per
# container, dispatches values inline, and only calls the primitive
# helpers (`_emit_string`, `_emit_number`, `_parse_object_key`) that
# cannot recurse. A shared `headers_scratch: List[UInt64]` collects
# each container's children's headers and is `memcpy`'d into
# `doc.tape` (and shrunk back) on container close, so we get a
# single amortized allocation over the whole document rather than
# one per container.
#
# `_find_matching_close` is avoided entirely: `positions` is
# monotonically increasing, so the next `]` / `}` for the current
# container is just the next position whose byte is `]` / `}` after
# the children have been fully consumed.
#
# Validation rules (trailing commas, double commas, leading commas,
# missing colons, missing values after colons, unquoted keys) all
# raise structured errors during the walk; coverage in
# `tests/test_stage2_tape.mojo`.

from std.collections import List
from std.memory import bitcast, unsafe_memcpy

comptime _INLINE_PAYLOAD_MASK: UInt64 = (UInt64(1) << 60) - 1

from ..errors import parse_error
from .validate import (
    ESC_BAD_CHAR,
    ESC_OK,
    ESC_TRAILING_BACKSLASH,
    STR_CONTROL,
    STR_ESCAPE,
    STR_NON_ASCII,
    find_control_char,
    first_invalid_utf8,
    is_valid_utf8,
    is_ws,
    scan_string_body,
    skip_ws,
    validate_escapes,
)
from ..unicode import unescape_json_string_span
from ..document import (
    Document,
    pack_tape_entry,
    pack_pair,
    TAPE_TAG_NULL,
    TAPE_TAG_BOOL,
    TAPE_TAG_INT,
    TAPE_TAG_INT_POOL,
    TAPE_TAG_UINT,
    _INLINE_INT_LIMIT,
    TAPE_TAG_FLOAT,
    TAPE_TAG_STRING,
    TAPE_TAG_STRING_OWNED,
    TAPE_TAG_ARRAY,
    TAPE_TAG_OBJECT,
    TAPE_TAG_KEY,
    TAPE_TAG_KEY_INLINE,
)
from .stage1_scalar import StructuralIndex, POS_HAS_ESCAPE, POS_OFFSET_MASK
from .stage1 import parse_structural_simd_fused
from .stage1_scalar import parse_structural_scalar
from .number_parse import (
    NUM_ERR_LEADING_ZERO,
    NUM_FLOAT,
    NUM_INVALID,
    NUM_UINT,
    scan_number,
)

# Endian-safe 4-byte literal constants for single-compare matching.
comptime _LIT_NULL: UInt32 = bitcast[DType.uint32, 1](
    SIMD[DType.uint8, 4](
        UInt8(ord("n")), UInt8(ord("u")), UInt8(ord("l")), UInt8(ord("l"))
    )
)
comptime _LIT_TRUE: UInt32 = bitcast[DType.uint32, 1](
    SIMD[DType.uint8, 4](
        UInt8(ord("t")), UInt8(ord("r")), UInt8(ord("u")), UInt8(ord("e"))
    )
)
comptime _LIT_FALS: UInt32 = bitcast[DType.uint32, 1](
    SIMD[DType.uint8, 4](
        UInt8(ord("f")), UInt8(ord("a")), UInt8(ord("l")), UInt8(ord("s"))
    )
)


# ---------------------------------------------------------------------------
# Whitespace + primitive end helpers
# ---------------------------------------------------------------------------


def _hex2(c: UInt8) -> String:
    """Two lowercase hexadecimal digits."""
    comptime digits = "0123456789abcdef"
    var out = String()
    out += digits[byte = Int(c >> 4) : Int(c >> 4) + 1]
    out += digits[byte = Int(c & 0xF) : Int(c & 0xF) + 1]
    return out^


def _byte_label(c: UInt8) -> String:
    """A byte as it should appear in an error message.

    Printable ASCII shows as itself in quotes; anything else shows as
    its hexadecimal value. Passing a raw byte to `chr` would re-encode
    everything at or above 0x80 as its own code point, so the message
    would name a character the document does not contain.
    """
    if c >= UInt8(0x20) and c < UInt8(0x7F):
        return "'" + chr(Int(c)) + "'"
    return "byte 0x" + _hex2(c)


def _escape_label(c: UInt8) -> String:
    """The escape sequence `\\<c>`, for an invalid-escape message."""
    if c >= UInt8(0x20) and c < UInt8(0x7F):
        return "'\\" + chr(Int(c)) + "'"
    return "'\\x" + _hex2(c) + "'"


# ---------------------------------------------------------------------------
# Convenience: full parse from a raw input string into a tape-backed
# `Document`.
# ---------------------------------------------------------------------------


def parse_two_pass_tape[
    force_scalar: Bool = False
](var input: String, max_depth: Int = 0) raises -> Document:
    """End-to-end stage 1 + stage 2 parse that emits a `Document`.

    Parameters:
        force_scalar: When False (default), use the fused SIMD stage 1
            implementation (`stage1.parse_structural_simd_fused`). When
            True, use the scalar oracle -- useful for differential
            testing. Both produce identical output.

    Args:
        input: JSON input. The returned `Document` owns this string,
            so its bytes can back zero-copy string slices on the tape.
        max_depth: Maximum container nesting depth. `0` means unlimited.

    Returns:
        Owned `Document` with the root at `Document.root()`.
    """
    comptime if force_scalar:
        var index = parse_structural_scalar(input)
        return parse_into_document(input^, index, max_depth=max_depth)
    else:
        var index = parse_structural_simd_fused(input.as_bytes())
        return _parse_into_document_fused(input^, index, max_depth=max_depth)


def parse_bytes_to_document(
    bytes: Span[UInt8, _], max_depth: Int = 0
) raises -> Document:
    """Parse raw JSON bytes into a `Document` in a single SIMD stage-1 pass.

    Runs fused SIMD stage 1 (structural indexing + Keiser-Lemire UTF-8
    validation + control-char/escape flagging) directly on `bytes`.
    Invalid UTF-8 raises before constructing `String(unsafe_from_utf8=...)`,
    eliminating the separate full-input `is_valid_utf8` pass.
    """
    var index = parse_structural_simd_fused(bytes)
    if index.has_invalid_utf8:
        raise Error("invalid UTF-8 in input")
    var owned = String(unsafe_from_utf8=bytes)
    return _parse_into_document_fused(owned^, index, max_depth=max_depth)


# ---------------------------------------------------------------------------
# Iterative tape-emitting walker
#
# `parse_into_document` walks a `StructuralIndex` with an explicit
# work stack -- one `_Frame` per open container ancestor -- and emits
# entries directly into `doc.tape`. Primitive helpers (`_emit_string`,
# `_emit_number`, `_parse_object_key`) are defined below; they don't
# recurse, so they stay as functions.
#
# Each outer iteration does one of:
#   (a) emit a primitive at `cursor` and enter the attach phase
#   (b) open a container at `cursor` (push frame) and loop back to
#       parse the first child
#
# The inner "attach" loop walks back up the stack when a value sits
# at one or more matching closes (e.g. `]]]` after the last leaf),
# emitting each container header in turn.
# ---------------------------------------------------------------------------


struct _Frame(Copyable):
    """One open container on the work stack."""

    var kind: UInt8  # _FRAME_ARRAY or _FRAME_OBJECT
    var headers_lo: Int  # checkpoint into headers_scratch

    @always_inline
    def __init__(out self, kind: UInt8, headers_lo: Int):
        self.kind = kind
        self.headers_lo = headers_lo


comptime _FRAME_ARRAY: UInt8 = 0
comptime _FRAME_OBJECT: UInt8 = 1


def parse_into_document(
    var input: String, index: StructuralIndex, max_depth: Int = 0
) raises -> Document:
    """Build a `Document` (tape + side pools) by walking the structural
    index over `input`. The returned document owns `input`.

    Args:
        input: Original JSON bytes.
        index: Output of stage 1. Borrowed immutably -- `positions` is
            read in place, no copy on entry.
        max_depth: Maximum container nesting depth. `0` means unlimited.

    Returns:
        Owned `Document` whose root entry is the last tape slot.
    """
    if index.fused:
        return _parse_into_document_fused(input^, index, max_depth=max_depth)

    var n = input.byte_length()
    ref positions = index.positions

    var doc = Document(input^)

    # Pre-size: each structural position contributes ~0.5 - 1 tape
    # entries (open/close/comma/colon are bookkeeping; quote pairs and
    # the primitives between commas are the entries). On twitter and
    # citm `len(tape) / len(positions)` is around 0.55, so reserving
    # `len(positions)` is a slight over-estimate that keeps the tape
    # vector from reallocating mid-walk. The +8 covers the root
    # primitive case (positions can be empty for `42`).
    doc.tape.reserve(len(positions) + 8)
    var side_hint = len(positions) // 8 + 4
    doc.float_pool.reserve(side_hint)
    doc.string_pool.reserve(side_hint)
    doc.key_pool.reserve(side_hint)

    # Shared scratch for collecting children's headers across all
    # frames. Each frame uses a contiguous slice `[lo, len(scratch))`
    # and shrinks back to `lo` at close.
    var headers_scratch = List[UInt64]()
    headers_scratch.reserve(64)

    var stack = List[_Frame]()
    stack.reserve(32)

    var pos_idx = 0
    # RFC 8259 section 8.1 lets a reader ignore a byte order mark, and
    # enough producers emit one that refusing is not useful behaviour.
    # The typed reader skips it too; the two paths have to agree about
    # which documents exist.
    var bom = 0
    if (
        n >= 3
        and doc.input.as_bytes()[0] == UInt8(0xEF)
        and doc.input.as_bytes()[1] == UInt8(0xBB)
        and doc.input.as_bytes()[2] == UInt8(0xBF)
    ):
        bom = 3
    var doc_start = skip_ws(doc.input.as_bytes(), bom, n)
    var cursor = doc_start

    var root_header: UInt64 = 0
    var root_value_end = doc_start
    var have_root = False

    while not have_root:
        # --- PARSE_VALUE phase ----------------------------------------
        # Emit a primitive, OR open a container (push frame + continue).
        var bytes = doc.input.as_bytes()
        var i = skip_ws(bytes, cursor, n)
        if i >= n:
            raise parse_error("empty input", doc.input.as_bytes(), 0)

        var c = bytes[i]
        var value_header: UInt64
        var value_end: Int

        if c == UInt8(ord("{")):
            if pos_idx >= len(positions) or Int(positions[pos_idx]) != i:
                raise parse_error(
                    "internal: structural index desync at an object",
                    doc.input.as_bytes(),
                    i,
                )
            pos_idx += 1

            if max_depth > 0 and len(stack) + 1 > max_depth:
                raise parse_error(
                    "JSON exceeds maximum depth of " + String(max_depth),
                    doc.input.as_bytes(),
                    i,
                )

            var headers_lo = len(headers_scratch)
            var after_open = skip_ws(bytes, i + 1, n)
            var bytes_ref = doc.input.as_bytes()

            if (
                pos_idx < len(positions)
                and Int(positions[pos_idx]) == after_open
                and after_open < n
                and bytes_ref[after_open] == UInt8(ord("}"))
            ):
                # Empty object fast path -- no frame push.
                pos_idx += 1
                var child_start = len(doc.tape)
                value_header = pack_tape_entry(
                    TAPE_TAG_OBJECT,
                    pack_pair(UInt64(0), UInt64(child_start)),
                )
                value_end = after_open + 1
                # Fall through to ATTACH phase below.
            else:
                if after_open >= n:
                    raise parse_error(
                        "unterminated object", doc.input.as_bytes(), after_open
                    )
                if bytes_ref[after_open] == UInt8(ord(",")):
                    raise parse_error(
                        "leading comma in object",
                        doc.input.as_bytes(),
                        after_open,
                    )

                stack.append(_Frame(_FRAME_OBJECT, headers_lo))
                cursor = _parse_object_key(
                    doc, positions, pos_idx, headers_scratch, after_open, n
                )
                continue  # outer loop: parse the value at cursor

        elif c == UInt8(ord("[")):
            if pos_idx >= len(positions) or Int(positions[pos_idx]) != i:
                raise parse_error(
                    "internal: structural index desync at an array",
                    doc.input.as_bytes(),
                    i,
                )
            pos_idx += 1

            if max_depth > 0 and len(stack) + 1 > max_depth:
                raise parse_error(
                    "JSON exceeds maximum depth of " + String(max_depth),
                    doc.input.as_bytes(),
                    i,
                )

            var headers_lo = len(headers_scratch)
            var after_open = skip_ws(bytes, i + 1, n)
            var bytes_ref = doc.input.as_bytes()

            if (
                pos_idx < len(positions)
                and Int(positions[pos_idx]) == after_open
                and after_open < n
                and bytes_ref[after_open] == UInt8(ord("]"))
            ):
                # Empty array fast path -- no frame push.
                pos_idx += 1
                var child_start = len(doc.tape)
                value_header = pack_tape_entry(
                    TAPE_TAG_ARRAY,
                    pack_pair(UInt64(0), UInt64(child_start)),
                )
                value_end = after_open + 1
                # Fall through to ATTACH phase below.
            else:
                if after_open >= n:
                    raise parse_error(
                        "unterminated array", doc.input.as_bytes(), after_open
                    )
                if bytes_ref[after_open] == UInt8(ord(",")):
                    raise parse_error(
                        "leading comma in array",
                        doc.input.as_bytes(),
                        after_open,
                    )

                stack.append(_Frame(_FRAME_ARRAY, headers_lo))
                cursor = after_open
                continue  # outer loop: parse the value at cursor

        elif c == UInt8(ord('"')):
            if pos_idx >= len(positions) or Int(positions[pos_idx]) != i:
                raise parse_error(
                    "internal: structural index desync at a string",
                    doc.input.as_bytes(),
                    i,
                )
            pos_idx += 1
            if pos_idx >= len(positions):
                raise parse_error(
                    "unterminated string", doc.input.as_bytes(), i
                )
            var close_quote = Int(positions[pos_idx])
            pos_idx += 1
            value_end = close_quote + 1
            value_header = _emit_text_slow[False](
                bytes, doc.string_pool, i + 1, close_quote, False
            )

        elif c == UInt8(ord("n")):
            if (
                i + 4 > n
                or bytes[i + 1] != UInt8(ord("u"))
                or bytes[i + 2] != UInt8(ord("l"))
                or bytes[i + 3] != UInt8(ord("l"))
            ):
                raise parse_error(
                    "expected 'null' literal", doc.input.as_bytes(), i
                )
            value_header = pack_tape_entry(TAPE_TAG_NULL, 0)
            value_end = i + 4

        elif c == UInt8(ord("t")):
            if (
                i + 4 > n
                or bytes[i + 1] != UInt8(ord("r"))
                or bytes[i + 2] != UInt8(ord("u"))
                or bytes[i + 3] != UInt8(ord("e"))
            ):
                raise parse_error(
                    "expected 'true' literal", doc.input.as_bytes(), i
                )
            value_header = pack_tape_entry(TAPE_TAG_BOOL, 1)
            value_end = i + 4

        elif c == UInt8(ord("f")):
            if (
                i + 5 > n
                or bytes[i + 1] != UInt8(ord("a"))
                or bytes[i + 2] != UInt8(ord("l"))
                or bytes[i + 3] != UInt8(ord("s"))
                or bytes[i + 4] != UInt8(ord("e"))
            ):
                raise parse_error(
                    "expected 'false' literal", doc.input.as_bytes(), i
                )
            value_header = pack_tape_entry(TAPE_TAG_BOOL, 0)
            value_end = i + 5

        elif c == UInt8(ord("-")) or (
            c >= UInt8(ord("0")) and c <= UInt8(ord("9"))
        ):
            var v_end = i
            value_header = _emit_number_ptr(
                bytes, doc.float_pool, doc.int_pool, v_end, i, n
            )
            value_end = v_end

        else:
            raise parse_error(
                "unexpected character " + _byte_label(bytes[i]),
                doc.input.as_bytes(),
                i,
            )

        # --- ATTACH phase ---------------------------------------------
        # Attach `value_header` to its parent (or set as root). After
        # a container close the container's own header becomes the
        # new pending value, so we may chain through several closes
        # (e.g. `]]]`) before parsing the next sibling.
        while True:
            if len(stack) == 0:
                root_header = value_header
                root_value_end = value_end
                have_root = True
                break  # inner; outer exits because have_root is set

            headers_scratch.append(value_header)

            var bytes2 = doc.input.as_bytes()
            var j = skip_ws(bytes2, value_end, n)
            var top = stack[len(stack) - 1].copy()
            var is_array = top.kind == _FRAME_ARRAY

            if j >= n:
                if is_array:
                    raise parse_error(
                        "unterminated array", doc.input.as_bytes(), j
                    )
                else:
                    raise parse_error(
                        "unterminated object", doc.input.as_bytes(), j
                    )

            var b = bytes2[j]
            var matching_close = UInt8(ord("]")) if is_array else UInt8(
                ord("}")
            )

            if b == matching_close:
                if pos_idx >= len(positions) or Int(positions[pos_idx]) != j:
                    if is_array:
                        raise parse_error(
                            (
                                "internal: structural index desync closing an"
                                " array"
                            ),
                            doc.input.as_bytes(),
                            j,
                        )
                    else:
                        raise parse_error(
                            (
                                "internal: structural index desync closing an"
                                " object"
                            ),
                            doc.input.as_bytes(),
                            j,
                        )
                pos_idx += 1

                # Flush this frame's children (scratch[headers_lo:])
                # into the tape and shrink scratch back to the
                # checkpoint.
                var count = len(headers_scratch) - top.headers_lo
                var child_start = len(doc.tape)
                if count > 0:
                    doc.tape.resize(child_start + count, 0)
                    unsafe_memcpy(
                        dest=doc.tape.unsafe_ptr().unsafe_offset(child_start),
                        src=headers_scratch.unsafe_ptr().unsafe_offset(
                            top.headers_lo
                        ),
                        count=count,
                    )
                headers_scratch.shrink(top.headers_lo)

                if is_array:
                    value_header = pack_tape_entry(
                        TAPE_TAG_ARRAY,
                        pack_pair(UInt64(count), UInt64(child_start)),
                    )
                else:
                    var pair_count = count // 2
                    value_header = pack_tape_entry(
                        TAPE_TAG_OBJECT,
                        pack_pair(UInt64(pair_count), UInt64(child_start)),
                    )

                value_end = j + 1
                _ = stack.pop()
                # Continue inner loop: this container header is now
                # the pending value and attaches to its own parent.
                continue

            if b != UInt8(ord(",")):
                if is_array:
                    raise parse_error(
                        "expected ',' or ']' in array", doc.input.as_bytes(), j
                    )
                else:
                    raise parse_error(
                        "expected ',' or '}' in object", doc.input.as_bytes(), j
                    )

            if pos_idx >= len(positions) or Int(positions[pos_idx]) != j:
                if is_array:
                    raise parse_error(
                        (
                            "internal: structural index desync after an array"
                            " comma"
                        ),
                        doc.input.as_bytes(),
                        j,
                    )
                else:
                    raise parse_error(
                        (
                            "internal: structural index desync after an object"
                            " comma"
                        ),
                        doc.input.as_bytes(),
                        j,
                    )
            pos_idx += 1

            var next_cursor = skip_ws(bytes2, j + 1, n)
            if next_cursor >= n:
                if is_array:
                    raise parse_error(
                        "trailing comma in array", doc.input.as_bytes(), j
                    )
                else:
                    raise parse_error(
                        "trailing comma in object", doc.input.as_bytes(), j
                    )
            var nb = bytes2[next_cursor]
            if nb == matching_close:
                if is_array:
                    raise parse_error(
                        "trailing comma in array", doc.input.as_bytes(), j
                    )
                else:
                    raise parse_error(
                        "trailing comma in object", doc.input.as_bytes(), j
                    )
            if is_array and nb == UInt8(ord(",")):
                raise parse_error(
                    "empty element between commas in array",
                    doc.input.as_bytes(),
                    next_cursor,
                )

            if is_array:
                cursor = next_cursor
            else:
                cursor = _parse_object_key(
                    doc, positions, pos_idx, headers_scratch, next_cursor, n
                )
            break  # inner; outer parses next value at cursor

    # Trailing-content check: nothing but whitespace allowed after the
    # top-level value.
    var bytes_final = doc.input.as_bytes()
    var t = root_value_end
    while t < n:
        if not is_ws(bytes_final[t]):
            raise parse_error(
                "trailing content after top-level value",
                doc.input.as_bytes(),
                t,
            )
        t += 1

    # Root is the last appended entry.
    doc.tape.append(root_header)
    return doc^


# ---------------------------------------------------------------------------
# Non-recursive emitters used by `parse_into_document`.
# Each helper:
#   - reads `positions[pos_idx..]` and `bytes` starting at `start`,
#   - returns this value's own header (the caller decides whether to
#     append it to `doc.tape` directly or stash it in
#     `headers_scratch`),
#   - advances `pos_idx` and `value_end` so the caller knows how far
#     into the input it consumed.
# ---------------------------------------------------------------------------


def _parse_object_key(
    mut doc: Document,
    positions: List[UInt32],
    mut pos_idx: Int,
    mut headers_scratch: List[UInt64],
    cursor: Int,
    n: Int,
) raises -> Int:
    """Parse one OBJECT key + colon starting at `cursor` (must point at
    an opening quote). Appends the key header (TAPE_TAG_KEY or
    TAPE_TAG_KEY_INLINE) to `headers_scratch`, advances `pos_idx`
    past both key-quote positions plus the colon position, and
    returns the byte offset where the value starts (whitespace
    already skipped). Error messages match the recursive emitter so
    `tests/test_stage2_tape.mojo` stays green."""
    var bytes = doc.input.as_bytes()
    if bytes[cursor] != UInt8(ord('"')):
        raise parse_error("expected string key", doc.input.as_bytes(), cursor)

    if pos_idx + 1 >= len(positions) or Int(positions[pos_idx]) != cursor:
        raise parse_error(
            "internal: structural index desync at an object key",
            doc.input.as_bytes(),
            cursor,
        )
    var key_close = Int(positions[pos_idx + 1])
    pos_idx += 2

    var key_header = _emit_text_slow[True](
        bytes, doc.key_pool, cursor + 1, key_close, False
    )

    var after_key = skip_ws(bytes, key_close + 1, n)
    if after_key >= n or bytes[after_key] != UInt8(ord(":")):
        raise parse_error(
            "expected ':' after object key", doc.input.as_bytes(), after_key
        )
    var value_start = skip_ws(bytes, after_key + 1, n)
    if value_start >= n:
        raise parse_error(
            "missing value after ':'", doc.input.as_bytes(), after_key
        )

    headers_scratch.append(key_header)

    if pos_idx >= len(positions) or Int(positions[pos_idx]) != after_key:
        raise parse_error(
            "internal: structural index desync at an object colon",
            doc.input.as_bytes(),
            after_key,
        )
    pos_idx += 1

    return value_start


# ---------------------------------------------------------------------------
# Fused Stage 2 fast path (zero `skip_ws`, zero-rescan clean strings/keys,
# hoisted raw pointers, 4-byte literal loads, raw-pointer tape/scratch writes)
# ---------------------------------------------------------------------------


@no_inline
def _emit_text_slow[
    is_key: Bool
](
    input_bytes: Span[UInt8, _],
    mut pool: List[String],
    start_idx: Int,
    end_idx: Int,
    clean_doc: Bool,
) raises -> UInt64:
    """Validate and emit one string value (`is_key=False`) or object key
    (`is_key=True`). Handles escaped text and documents not cleared by
    stage 1's clean-ASCII fast path."""
    comptime INLINE_TAG = TAPE_TAG_KEY_INLINE if is_key else TAPE_TAG_STRING
    comptime OWNED_TAG = TAPE_TAG_KEY if is_key else TAPE_TAG_STRING_OWNED

    if not clean_doc:
        var flags = scan_string_body(input_bytes, start_idx, end_idx)
        if flags & STR_CONTROL != 0:
            var at = find_control_char(input_bytes, start_idx, end_idx)
            raise parse_error(
                "control character "
                + _byte_label(input_bytes[at])
                + " in string",
                input_bytes,
                at,
            )
        if flags & STR_NON_ASCII != 0:
            if not is_valid_utf8(input_bytes[start_idx:end_idx]):
                var at = first_invalid_utf8(input_bytes, start_idx, end_idx)
                raise parse_error("invalid UTF-8 in string", input_bytes, at)
        if flags & STR_ESCAPE == 0:
            return pack_tape_entry(
                INLINE_TAG,
                pack_pair(UInt64(start_idx), UInt64(end_idx - start_idx)),
            )

    var err_pos = start_idx
    var code = validate_escapes(input_bytes, start_idx, end_idx, False, err_pos)
    if code == ESC_TRAILING_BACKSLASH:
        raise parse_error("trailing backslash in string", input_bytes, err_pos)
    if code == ESC_BAD_CHAR:
        raise parse_error(
            "invalid escape " + _escape_label(input_bytes[err_pos + 1]),
            input_bytes,
            err_pos,
        )
    if code != ESC_OK:
        raise parse_error("invalid \\u escape", input_bytes, err_pos)
    var unescaped = unescape_json_string_span(input_bytes, start_idx, end_idx)
    var s = String(unsafe_from_utf8=unescaped)
    var pool_idx = len(pool)
    pool.append(s^)
    return pack_tape_entry(OWNED_TAG, UInt64(pool_idx))


@no_inline
def _raise_bad_delim(
    input_bytes: Span[UInt8, _], stack: List[_Frame], v_end: Int
) raises:
    if len(stack) == 0:
        raise parse_error(
            "trailing content after top-level value", input_bytes, v_end
        )
    if stack[len(stack) - 1].kind == _FRAME_ARRAY:
        raise parse_error("expected ',' or ']' in array", input_bytes, v_end)
    raise parse_error("expected ',' or '}' in object", input_bytes, v_end)


@always_inline
def _parse_key_and_colon_fused[
    bo: Origin, po: Origin
](
    input_bytes: Span[UInt8, bo],
    mut key_pool: List[String],
    pos_ptr: Pointer[UInt32, po],
    npos: Int,
    mut pos_idx: Int,
    n: Int,
    clean_doc: Bool,
) raises -> UInt64:
    """Parse one object key and its following `:` from the fused token
    index. Advances `pos_idx` past open quote, close quote, and colon."""
    var ptr = input_bytes.unsafe_ptr()
    var raw_k = pos_ptr[unsafe_offset=pos_idx]
    var k_open = Int(raw_k & POS_OFFSET_MASK)
    if ptr[unsafe_offset=k_open] != UInt8(ord('"')):
        raise parse_error("expected string key", input_bytes, k_open)
    pos_idx += 1
    if pos_idx >= npos:
        raise parse_error("unterminated string", input_bytes, k_open)
    var k_close = Int(pos_ptr[unsafe_offset=pos_idx])
    pos_idx += 1

    var k_start = k_open + 1
    var k_len = k_close - k_start
    var key_header: UInt64
    if clean_doc and (raw_k & POS_HAS_ESCAPE) == 0:
        key_header = pack_tape_entry(
            TAPE_TAG_KEY_INLINE,
            pack_pair(UInt64(k_start), UInt64(k_len)),
        )
    else:
        key_header = _emit_text_slow[True](
            input_bytes, key_pool, k_start, k_close, clean_doc
        )

    if pos_idx >= npos:
        raise parse_error("expected ':' after object key", input_bytes, n)
    var colon_pos = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
    if ptr[unsafe_offset=colon_pos] != UInt8(ord(":")):
        raise parse_error(
            "expected ':' after object key", input_bytes, colon_pos
        )
    pos_idx += 1
    if pos_idx >= npos:
        raise parse_error("missing value after ':'", input_bytes, colon_pos)
    return key_header


@always_inline
def _emit_number_ptr[
    bo: Origin
](
    input_bytes: Span[UInt8, bo],
    mut float_pool: List[Float64],
    mut int_pool: List[Int64],
    mut value_end: Int,
    start: Int,
    n: Int,
) raises -> UInt64:
    """Fast number emitter using a hoisted input byte span."""
    var ptr = input_bytes.unsafe_ptr()
    var negative = ptr[unsafe_offset=start] == UInt8(ord("-"))
    var dstart = start + Int(negative)
    if dstart < n:
        var lead = ptr[unsafe_offset=dstart]
        if lead == UInt8(ord("0")) and not negative:
            var i = dstart + 1
            var after = ptr[unsafe_offset=i] if i < n else UInt8(0)
            if not (
                (after >= UInt8(ord("0")) and after <= UInt8(ord("9")))
                or after == UInt8(ord("."))
                or after == UInt8(ord("e"))
                or after == UInt8(ord("E"))
            ):
                value_end = i
                return pack_tape_entry(TAPE_TAG_INT, 0)
        elif lead > UInt8(ord("0")) and lead <= UInt8(ord("9")):
            var acc = UInt64(lead) - UInt64(ord("0"))
            var i = dstart + 1
            var stop = min(n, dstart + 17)
            while i < stop:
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
                value_end = i
                var signed = -Int64(acc) if negative else Int64(acc)
                return pack_tape_entry(
                    TAPE_TAG_INT, UInt64(signed) & _INLINE_PAYLOAD_MASK
                )

    var token = scan_number(input_bytes, start, n)

    if token.kind == NUM_INVALID:
        if token.err == NUM_ERR_LEADING_ZERO:
            raise parse_error("leading zeros in number", input_bytes, token.end)
        raise parse_error("invalid number", input_bytes, token.end)

    value_end = token.end

    if token.kind == NUM_FLOAT:
        var pool_idx = len(float_pool)
        float_pool.append(token.float_value)
        return pack_tape_entry(TAPE_TAG_FLOAT, UInt64(pool_idx))

    if token.kind == NUM_UINT:
        var pool_idx = len(int_pool)
        int_pool.append(bitcast[DType.int64](token.uint_value))
        return pack_tape_entry(TAPE_TAG_UINT, UInt64(pool_idx))

    if (
        token.int_value >= -_INLINE_INT_LIMIT
        and token.int_value < _INLINE_INT_LIMIT
    ):
        var payload = UInt64(token.int_value) & _INLINE_PAYLOAD_MASK
        return pack_tape_entry(TAPE_TAG_INT, payload)
    var int_idx = len(int_pool)
    int_pool.append(token.int_value)
    return pack_tape_entry(TAPE_TAG_INT_POOL, UInt64(int_idx))


def _parse_into_document_fused(
    var input: String, index: StructuralIndex, max_depth: Int = 0
) raises -> Document:
    """Fast stage 2 walker for `parse_structural_simd_fused` indices.

    Eliminates all `_skip_ws` calls (stage 1 emitted pseudo-structural
    primitive starts), skips `scan_string_body` / `is_valid_utf8` on every
    clean string and key (stage 1 validated UTF-8, control chars, and
    stamped `POS_HAS_ESCAPE`), hoists all raw pointers once, uses 4-byte
    loads for `null`/`true`/`fals`+`e`, and writes `headers_scratch` and
    `doc.tape` directly via raw pointers.
    """
    var doc = Document(input^)
    var input_bytes = doc.input.as_bytes()
    var n = len(input_bytes)
    var ptr = input_bytes.unsafe_ptr()
    var pos_ptr = index.positions.unsafe_ptr()
    var npos = len(index.positions)

    if npos == 0:
        raise parse_error("empty input", input_bytes, 0)

    var clean_doc = (
        (not index.has_control_in_string)
        and (not index.has_invalid_utf8)
        and index.has_escape_flags
    )

    var tape_cap = (npos * 2) // 3 + 16
    doc.tape = List[UInt64](unsafe_uninit_length=tape_cap)
    var tape_ptr = doc.tape.unsafe_ptr()
    var tape_len = 0

    var scratch_cap = 1024
    var headers_scratch = List[UInt64](unsafe_uninit_length=scratch_cap)
    var scratch_ptr = headers_scratch.unsafe_ptr()
    var scratch_len = 0

    var stack = List[_Frame]()
    stack.reserve(32)

    var pos_idx = 0
    var root_header: UInt64 = 0
    var have_root = False

    while not have_root:
        if pos_idx >= npos:
            raise parse_error("empty input", doc.input.as_bytes(), 0)

        var raw_pos = pos_ptr[unsafe_offset=pos_idx]
        var i = Int(raw_pos & POS_OFFSET_MASK)
        var c = ptr[unsafe_offset=i]
        var value_header: UInt64

        if c == UInt8(ord('"')):
            pos_idx += 1
            if pos_idx >= npos:
                raise parse_error(
                    "unterminated string", doc.input.as_bytes(), i
                )
            var close_quote = Int(pos_ptr[unsafe_offset=pos_idx])
            pos_idx += 1
            var start_idx = i + 1
            var str_len = close_quote - start_idx
            if clean_doc and (raw_pos & POS_HAS_ESCAPE) == 0:
                value_header = pack_tape_entry(
                    TAPE_TAG_STRING,
                    pack_pair(UInt64(start_idx), UInt64(str_len)),
                )
            else:
                value_header = _emit_text_slow[False](
                    input_bytes,
                    doc.string_pool,
                    start_idx,
                    close_quote,
                    clean_doc,
                )

        elif c == UInt8(ord("{")):
            pos_idx += 1
            if max_depth > 0 and len(stack) + 1 > max_depth:
                raise parse_error(
                    "JSON exceeds maximum depth of " + String(max_depth),
                    doc.input.as_bytes(),
                    i,
                )
            if pos_idx >= npos:
                raise parse_error(
                    "unterminated object", doc.input.as_bytes(), n
                )
            var next_off = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
            var nb = ptr[unsafe_offset=next_off]
            if nb == UInt8(ord("}")):
                pos_idx += 1
                value_header = pack_tape_entry(
                    TAPE_TAG_OBJECT,
                    pack_pair(UInt64(0), UInt64(tape_len)),
                )
            else:
                if nb == UInt8(ord(",")):
                    raise parse_error(
                        "leading comma in object",
                        doc.input.as_bytes(),
                        next_off,
                    )
                var headers_lo = scratch_len
                stack.append(_Frame(_FRAME_OBJECT, headers_lo))
                var key_header = _parse_key_and_colon_fused(
                    input_bytes,
                    doc.key_pool,
                    pos_ptr,
                    npos,
                    pos_idx,
                    n,
                    clean_doc,
                )
                if scratch_len == scratch_cap:
                    scratch_cap *= 2
                    headers_scratch.resize(unsafe_uninit_length=scratch_cap)
                    scratch_ptr = headers_scratch.unsafe_ptr()
                scratch_ptr[unsafe_offset=scratch_len] = key_header
                scratch_len += 1
                continue

        elif c == UInt8(ord("[")):
            pos_idx += 1
            if max_depth > 0 and len(stack) + 1 > max_depth:
                raise parse_error(
                    "JSON exceeds maximum depth of " + String(max_depth),
                    doc.input.as_bytes(),
                    i,
                )
            if pos_idx >= npos:
                raise parse_error("unterminated array", doc.input.as_bytes(), n)
            var next_off = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
            var nb = ptr[unsafe_offset=next_off]
            if nb == UInt8(ord("]")):
                pos_idx += 1
                value_header = pack_tape_entry(
                    TAPE_TAG_ARRAY,
                    pack_pair(UInt64(0), UInt64(tape_len)),
                )
            else:
                if nb == UInt8(ord(",")):
                    raise parse_error(
                        "leading comma in array",
                        doc.input.as_bytes(),
                        next_off,
                    )
                stack.append(_Frame(_FRAME_ARRAY, scratch_len))
                continue

        elif c == UInt8(ord("-")) or (
            c >= UInt8(ord("0")) and c <= UInt8(ord("9"))
        ):
            pos_idx += 1
            var v_end = i
            value_header = _emit_number_ptr(
                input_bytes, doc.float_pool, doc.int_pool, v_end, i, n
            )
            if v_end < n and (
                pos_idx >= npos
                or v_end < Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
            ):
                if not is_ws(ptr[unsafe_offset=v_end]):
                    _raise_bad_delim(doc.input.as_bytes(), stack, v_end)

        elif c == UInt8(ord("n")):
            if (
                i + 4 > n
                or bitcast[DType.uint32, 1](ptr.unsafe_load[width=4](i))
                != _LIT_NULL
            ):
                raise parse_error(
                    "expected 'null' literal", doc.input.as_bytes(), i
                )
            pos_idx += 1
            var v_end = i + 4
            if v_end < n and (
                pos_idx >= npos
                or v_end < Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
            ):
                if not is_ws(ptr[unsafe_offset=v_end]):
                    _raise_bad_delim(doc.input.as_bytes(), stack, v_end)
            value_header = pack_tape_entry(TAPE_TAG_NULL, 0)

        elif c == UInt8(ord("t")):
            if (
                i + 4 > n
                or bitcast[DType.uint32, 1](ptr.unsafe_load[width=4](i))
                != _LIT_TRUE
            ):
                raise parse_error(
                    "expected 'true' literal", doc.input.as_bytes(), i
                )
            pos_idx += 1
            var v_end = i + 4
            if v_end < n and (
                pos_idx >= npos
                or v_end < Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
            ):
                if not is_ws(ptr[unsafe_offset=v_end]):
                    _raise_bad_delim(doc.input.as_bytes(), stack, v_end)
            value_header = pack_tape_entry(TAPE_TAG_BOOL, 1)

        elif c == UInt8(ord("f")):
            if (
                i + 5 > n
                or bitcast[DType.uint32, 1](ptr.unsafe_load[width=4](i))
                != _LIT_FALS
                or ptr[unsafe_offset=i + 4] != UInt8(ord("e"))
            ):
                raise parse_error(
                    "expected 'false' literal", doc.input.as_bytes(), i
                )
            pos_idx += 1
            var v_end = i + 5
            if v_end < n and (
                pos_idx >= npos
                or v_end < Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
            ):
                if not is_ws(ptr[unsafe_offset=v_end]):
                    _raise_bad_delim(doc.input.as_bytes(), stack, v_end)
            value_header = pack_tape_entry(TAPE_TAG_BOOL, 0)

        else:
            raise parse_error(
                "unexpected character " + _byte_label(c),
                doc.input.as_bytes(),
                i,
            )

        # --- ATTACH phase ---------------------------------------------
        while True:
            if len(stack) == 0:
                root_header = value_header
                have_root = True
                break

            if scratch_len == scratch_cap:
                scratch_cap *= 2
                headers_scratch.resize(unsafe_uninit_length=scratch_cap)
                scratch_ptr = headers_scratch.unsafe_ptr()
            scratch_ptr[unsafe_offset=scratch_len] = value_header
            scratch_len += 1

            var top_idx = len(stack) - 1
            var is_array = stack[top_idx].kind == _FRAME_ARRAY
            var headers_lo = stack[top_idx].headers_lo

            if pos_idx >= npos:
                if is_array:
                    raise parse_error(
                        "unterminated array", doc.input.as_bytes(), n
                    )
                raise parse_error(
                    "unterminated object", doc.input.as_bytes(), n
                )

            var j = Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK)
            var b = ptr[unsafe_offset=j]
            var matching_close = UInt8(ord("]")) if is_array else UInt8(
                ord("}")
            )

            if b == UInt8(ord(",")):
                pos_idx += 1
                if pos_idx >= npos:
                    if is_array:
                        raise parse_error(
                            "trailing comma in array", doc.input.as_bytes(), j
                        )
                    raise parse_error(
                        "trailing comma in object", doc.input.as_bytes(), j
                    )

                var next_i = Int(
                    pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK
                )
                var nb = ptr[unsafe_offset=next_i]
                if nb == matching_close:
                    if is_array:
                        raise parse_error(
                            "trailing comma in array", doc.input.as_bytes(), j
                        )
                    raise parse_error(
                        "trailing comma in object", doc.input.as_bytes(), j
                    )

                if is_array:
                    if nb == UInt8(ord(",")):
                        raise parse_error(
                            "empty element between commas in array",
                            doc.input.as_bytes(),
                            next_i,
                        )
                    break

                var key_header = _parse_key_and_colon_fused(
                    input_bytes,
                    doc.key_pool,
                    pos_ptr,
                    npos,
                    pos_idx,
                    n,
                    clean_doc,
                )
                if scratch_len == scratch_cap:
                    scratch_cap *= 2
                    headers_scratch.resize(unsafe_uninit_length=scratch_cap)
                    scratch_ptr = headers_scratch.unsafe_ptr()
                scratch_ptr[unsafe_offset=scratch_len] = key_header
                scratch_len += 1
                break

            if b == matching_close:
                pos_idx += 1
                var count = scratch_len - headers_lo
                var child_start = tape_len
                if count > 0:
                    if tape_len + count + 1 > tape_cap:
                        var new_cap = max(tape_cap * 2, tape_len + count + 8)
                        doc.tape.resize(unsafe_uninit_length=new_cap)
                        tape_ptr = doc.tape.unsafe_ptr()
                        tape_cap = new_cap
                    unsafe_memcpy(
                        dest=tape_ptr.unsafe_offset(child_start),
                        src=scratch_ptr.unsafe_offset(headers_lo),
                        count=count,
                    )
                    tape_len += count
                scratch_len = headers_lo

                if is_array:
                    value_header = pack_tape_entry(
                        TAPE_TAG_ARRAY,
                        pack_pair(UInt64(count), UInt64(child_start)),
                    )
                else:
                    value_header = pack_tape_entry(
                        TAPE_TAG_OBJECT,
                        pack_pair(UInt64(count // 2), UInt64(child_start)),
                    )
                _ = stack.pop()
                continue

            if is_array:
                raise parse_error(
                    "expected ',' or ']' in array", doc.input.as_bytes(), j
                )
            raise parse_error(
                "expected ',' or '}' in object", doc.input.as_bytes(), j
            )

    if pos_idx < npos:
        raise parse_error(
            "trailing content after top-level value",
            doc.input.as_bytes(),
            Int(pos_ptr[unsafe_offset=pos_idx] & POS_OFFSET_MASK),
        )

    if tape_len >= tape_cap:
        doc.tape.resize(unsafe_uninit_length=tape_len + 1)
        tape_ptr = doc.tape.unsafe_ptr()
    tape_ptr[unsafe_offset=tape_len] = root_header
    tape_len += 1
    doc.tape.shrink(tape_len)
    return doc^
