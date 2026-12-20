# Tests for CPU parsing (loads)

from std.pathlib import Path
from std.testing import (
    assert_equal,
    assert_true,
    assert_false,
    assert_raises,
    TestSuite,
)

from json import Parser, ParserConfig, dumps, loads


# =============================================================================
# Primitive Parsing
# =============================================================================


def test_loads_null() raises:
    """Test loading null."""
    var v = loads("null")
    assert_true(v.is_null(), "Should load null")


def test_loads_true() raises:
    """Test loading true."""
    var v = loads("true")
    assert_true(v.is_bool() and v.bool_value(), "Should load true")


def test_loads_false() raises:
    """Test loading false."""
    var v = loads("false")
    assert_true(v.is_bool() and not v.bool_value(), "Should load false")


def test_loads_int_positive() raises:
    """Test loading positive integer."""
    var v = loads("42")
    assert_true(v.is_int(), "Should load int")
    assert_equal(Int(v.int_value()), 42)


def test_loads_int_negative() raises:
    """Test loading negative integer."""
    var v = loads("-123")
    assert_equal(Int(v.int_value()), -123)


def test_loads_int_zero() raises:
    """Test loading zero."""
    var v = loads("0")
    assert_equal(Int(v.int_value()), 0)


def test_loads_float() raises:
    """Test loading float."""
    var v = loads("3.14")
    assert_true(v.is_float(), "Should load float")


def test_loads_float_scientific() raises:
    """Test loading scientific notation."""
    var v = loads("1.5e10")
    assert_true(v.is_float(), "Should load scientific")


def test_loads_float_negative_exp() raises:
    """Test loading negative exponent."""
    var v = loads("1e-5")
    assert_true(v.is_float(), "Should load negative exp")


# =============================================================================
# String Parsing
# =============================================================================


def test_loads_string() raises:
    """Test loading simple string."""
    var v = loads('"hello world"')
    assert_true(v.is_string(), "Should load string")
    assert_equal(v.string_value(), "hello world")


def test_loads_string_empty() raises:
    """Test loading empty string."""
    var v = loads('""')
    assert_equal(v.string_value(), "")


def test_loads_string_escape_newline() raises:
    """Test loading escaped newline."""
    var v = loads('"hello\\nworld"')
    assert_equal(v.string_value(), "hello\nworld")


def test_loads_string_escape_tab() raises:
    """Test loading escaped tab."""
    var v = loads('"hello\\tworld"')
    assert_equal(v.string_value(), "hello\tworld")


def test_loads_string_escape_quote() raises:
    """Test loading escaped quote."""
    var v = loads('"say \\"hello\\""')
    assert_equal(v.string_value(), 'say "hello"')


def test_loads_string_escape_backslash() raises:
    """Test loading escaped backslash."""
    var v = loads('"path\\\\file"')
    assert_equal(v.string_value(), "path\\file")


# =============================================================================
# Array Parsing
# =============================================================================


def test_loads_array_empty() raises:
    """Test loading empty array."""
    var v = loads("[]")
    assert_true(v.is_array(), "Should load array")


def test_loads_array_ints() raises:
    """Test loading array of ints."""
    var v = loads("[1, 2, 3]")
    assert_true(v.is_array(), "Should load array")


def test_loads_array_mixed() raises:
    """Test loading mixed array."""
    var v = loads('[1, "two", true, null]')
    assert_true(v.is_array(), "Should load mixed array")


def test_loads_array_nested() raises:
    """Test loading nested array."""
    var v = loads("[[1, 2], [3, 4]]")
    assert_true(v.is_array(), "Should load nested array")


# =============================================================================
# Object Parsing
# =============================================================================


def test_loads_object_empty() raises:
    """Test loading empty object."""
    var v = loads("{}")
    assert_true(v.is_object(), "Should load object")


def test_loads_object_simple() raises:
    """Test loading simple object."""
    var v = loads('{"name": "Alice", "age": 30}')
    assert_true(v.is_object(), "Should load object")


def test_loads_object_nested() raises:
    """Test loading nested object."""
    var v = loads('{"user": {"name": "Bob", "scores": [85, 90, 95]}}')
    assert_true(v.is_object(), "Should load nested")


# =============================================================================
# Whitespace Handling
# =============================================================================


def test_loads_whitespace_spaces() raises:
    """Test loading with spaces."""
    var v = loads('  {  "key"  :  "value"  }  ')
    assert_true(v.is_object(), "Should handle spaces")


def test_loads_whitespace_newlines() raises:
    """Test loading with newlines."""
    var v = loads('{\n"key":\n"value"\n}')
    assert_true(v.is_object(), "Should handle newlines")


def test_loads_whitespace_tabs() raises:
    """Test loading with tabs."""
    var v = loads('{\t"key":\t"value"\t}')
    assert_true(v.is_object(), "Should handle tabs")


# =============================================================================
# Error Handling
# =============================================================================


def test_error_empty() raises:
    """Test error on empty input."""
    var caught = False
    try:
        _ = loads("")
    except:
        caught = True
    assert_true(caught, "Should raise on empty")


def test_error_invalid() raises:
    """Test error on invalid JSON."""
    var caught = False
    try:
        _ = loads("invalid")
    except:
        caught = True
    assert_true(caught, "Should raise on invalid")


def test_error_unclosed_string() raises:
    """Test error on unclosed string."""
    var caught = False
    try:
        _ = loads('"unclosed')
    except:
        caught = True
    assert_true(caught, "Should raise on unclosed string")


def test_error_unclosed_array() raises:
    """Test error on unclosed array."""
    var caught = False
    try:
        _ = loads("[1, 2")
    except:
        caught = True
    assert_true(caught, "Should raise on unclosed array")


def test_error_unclosed_object() raises:
    """Test error on unclosed object."""
    var caught = False
    try:
        _ = loads('{"key": "value"')
    except:
        caught = True
    assert_true(caught, "Should raise on unclosed object")


def test_error_trailing_comma_array() raises:
    """Test error on trailing comma in array."""
    var caught = False
    try:
        _ = loads("[1, 2,]")
    except:
        caught = True
    assert_true(caught, "Should raise on trailing comma")


def test_error_trailing_comma_object() raises:
    """Test error on trailing comma in object."""
    var caught = False
    try:
        _ = loads('{"a": 1,}')
    except:
        caught = True
    assert_true(caught, "Should raise on trailing comma")


def test_error_message_has_context() raises:
    """An error names the place, not the pass that noticed."""
    var msg = String()
    try:
        _ = loads('{\n  "key": \n}')
    except e:
        msg = String(e)
    assert_true("line 3, column 1" in msg, msg)
    assert_true("(offset 12)" in msg, msg)
    assert_true("unexpected character" in msg, msg)
    assert_true("Near:" in msg, msg)
    assert_false("Stage 2" in msg, "internal pass names do not belong here")


def test_error_message_multiline() raises:
    """Line and column count from the start of the document."""
    var msg = String()
    var json = '{\n  "name": "test",\n  "value": \n}'
    try:
        _ = loads(json)
    except e:
        msg = String(e)
    assert_true("line 4, column 1" in msg, msg)


def test_error_context_keeps_non_ascii_intact() raises:
    """The context window copies bytes rather than re-encoding them.

    Building it with `chr` per byte turned every character above ASCII
    into two, so an error in a document with any non-English text
    described a document nobody had written.
    """
    var msg = String()
    try:
        _ = loads('{"café": }')
    except e:
        msg = String(e)
    assert_true("café" in msg, msg)


def test_error_names_the_offending_byte() raises:
    """A byte that is not printable is named in hex, not mangled."""
    var msg = String()
    try:
        _ = loads("[\x01]")
    except e:
        msg = String(e)
    assert_true("unexpected character byte 0x01" in msg, msg)


# =============================================================================
# Unicode Escape Tests
# =============================================================================


def test_unicode_escape_basic() raises:
    """Test basic unicode escape \\u0041 = 'A'."""
    var v = loads('"\\u0041"')
    assert_equal(v.string_value(), "A")


def test_unicode_escape_euro() raises:
    """Test unicode escape for euro sign \\u20AC."""
    var v = loads('"\\u20AC"')
    assert_equal(v.string_value(), "€")


def test_unicode_escape_mixed() raises:
    """Test mixed unicode and regular text."""
    var v = loads('"Hello \\u0057orld"')  # \u0057 = 'W'
    assert_equal(v.string_value(), "Hello World")


def test_unicode_escape_null_char() raises:
    """Test unicode null character \\u0000."""
    var v = loads('"a\\u0000b"')
    # Should have 3 characters: 'a', null, 'b'
    var s = v.string_value()
    assert_equal(len(s.as_bytes()), 3)


def test_unicode_surrogate_pair() raises:
    """Test surrogate pair for emoji (U+1F600 = 😀)."""
    # U+1F600 = D83D DE00 (surrogate pair)
    var v = loads('"\\uD83D\\uDE00"')
    var s = v.string_value()
    # 😀 in UTF-8 is 4 bytes: F0 9F 98 80
    assert_equal(len(s.as_bytes()), 4)


def test_unicode_in_object() raises:
    """Test unicode escapes in object values."""
    var v = loads('{"name": "\\u0041lice", "emoji": "\\u2764"}')
    assert_true(v.is_object(), "Should be object")


def test_loads_from_bytes() raises:
    """The byte overload parses the same document as the string one."""
    var text = String('{"a": [1, 2.5, "x"], "b": null}')
    var from_bytes = loads(text.as_bytes())
    assert_equal(dumps(from_bytes), dumps(loads(text)))

    var owned = List[UInt8](capacity=8)
    for byte in String("[1,2,3]").as_bytes():
        owned.append(byte)
    assert_equal(dumps(loads(Span(owned))), "[1,2,3]")

    var empty = List[UInt8]()
    var raised = False
    try:
        _ = loads(Span(empty))
    except:
        raised = True
    assert_true(raised)


def test_loads_from_bytes_rejects_invalid_utf8() raises:
    """A byte slice is not trusted to be well-formed text."""
    var bad = List[UInt8](capacity=4)
    bad.append(0x5B)
    bad.append(0xFF)
    bad.append(0x5D)
    var raised = False
    try:
        _ = loads(Span(bad))
    except:
        raised = True
    assert_true(raised)


def test_loads_bytes_with_config_max_depth() raises:
    """Stage-2 max_depth enforces depth on bytes and catches empty containers.
    """
    var d1 = ParserConfig(max_depth=1)
    assert_equal(dumps(loads(String("[]").as_bytes(), d1)), "[]")
    assert_equal(dumps(loads(String("{}").as_bytes(), d1)), "{}")
    assert_equal(dumps(loads(String("[1,2,3]").as_bytes(), d1)), "[1,2,3]")

    # Empty nested containers must still trip max_depth=1 before fast paths.
    var raised = False
    try:
        _ = loads(String("[[]]").as_bytes(), d1)
    except e:
        raised = True
        assert_true("maximum depth" in String(e), String(e))
    assert_true(raised, "[[]] must exceed max_depth=1")

    raised = False
    try:
        _ = loads(String('{"a":{}}').as_bytes(), d1)
    except e:
        raised = True
        assert_true("maximum depth" in String(e), String(e))
    assert_true(raised, '{"a":{}} must exceed max_depth=1')

    # Sibling containers at depth 2 fit within max_depth=2.
    var d2 = ParserConfig(max_depth=2)
    assert_equal(dumps(loads(String("[[],[]]").as_bytes(), d2)), "[[],[]]")
    assert_equal(
        dumps(loads(String('{"a":{},"b":[]}').as_bytes(), d2)),
        '{"a":{},"b":[]}',
    )

    # Invalid UTF-8 bytes are still rejected when config is passed.
    var bad = List[UInt8](capacity=4)
    bad.append(0x5B)
    bad.append(0xFF)
    bad.append(0x5D)
    raised = False
    try:
        _ = loads(Span(bad), ParserConfig(max_depth=8))
    except:
        raised = True
    assert_true(raised, "invalid UTF-8 bytes must raise with ParserConfig")

    # Lenient extensions and I-JSON also work through the byte overload.
    var lenient = ParserConfig(
        max_depth=3, allow_comments=True, allow_trailing_comma=True
    )
    var parsed = loads(String("[1, /* c */ 2,]").as_bytes(), lenient)
    assert_equal(dumps(parsed), "[1,2]")

    raised = False
    try:
        _ = loads(
            String('{"a":1,"a":2}').as_bytes(), ParserConfig.interoperable()
        )
    except:
        raised = True
    assert_true(raised, "ijson duplicate key must raise via bytes overload")


def test_reusable_parser_dom_shapes_and_arena() raises:
    """Reusable `Parser.parse()` across varying sizes, shapes, and escaped
    strings/keys (exercising `unescaped_buf` arena reset and buffer reuse)."""
    var parser = Parser()

    # 1. Tiny primitive (SSO length)
    var r0 = parser.parse("42")
    assert_equal(Int(r0.int_value()), 42)

    # 2. Larger object with escaped keys + escaped strings (heap buffer)
    var big = String(
        '{"k\\t1":"line1\\nline2\\u0021","arr":[1,2,3,12345678901234567,-9876543210],'
        '"nested":{"msg":"hello\\uD83D\\uDE00","flag":true,"empty":null}}'
    )
    var r1 = parser.parse(big)
    assert_equal(r1["k\t1"].string_value(), "line1\nline2!")
    assert_equal(String(r1["k\t1"].string_span()), "line1\nline2!")
    assert_equal(r1["arr"][3].int_value(), Int64(12345678901234567))
    assert_equal(r1["arr"][4].int_value(), Int64(-9876543210))
    assert_equal(r1["nested"]["msg"].string_value(), "hello\U0001F600")
    assert_true(r1["nested"]["flag"].bool_value())
    assert_true(r1["nested"]["empty"].is_null())
    assert_equal(len(parser.document().string_pool), 0)
    assert_equal(len(parser.document().key_pool), 0)
    assert_true(len(parser.document().unescaped_buf) > 0)

    # 3. Shrink back to a small clean document (must not retain stale arena bytes)
    var r2 = parser.parse('{"x":"clean"}')
    assert_equal(String(r2["x"].string_span()), "clean")
    assert_equal(len(parser.document().unescaped_buf), 0)

    # 4. Empty array / object
    var r3 = parser.parse("[]")
    assert_equal(len(r3), 0)
    var r4 = parser.parse("{}")
    assert_equal(len(r4), 0)


def test_reusable_parser_error_recovery() raises:
    """Failed `Parser.parse()` calls (syntax, max_depth, invalid UTF-8, empty)
    must leave the workspace clean for subsequent valid parses."""
    var parser = Parser()

    var ok0 = parser.parse('{"seed":1}')
    assert_equal(Int(ok0["seed"].int_value()), 1)

    with assert_raises():
        _ = parser.parse('{"broken": [1, 2,]}')

    with assert_raises():
        _ = parser.parse("[[[]]]", max_depth=2)

    with assert_raises():
        _ = parser.parse("")

    var bad_utf8 = List[UInt8]()
    bad_utf8.append(UInt8(ord('"')))
    bad_utf8.append(UInt8(0xFF))
    bad_utf8.append(UInt8(ord('"')))
    with assert_raises():
        _ = parser.parse(Span(bad_utf8))

    # Subsequent valid parse must succeed cleanly with exact values.
    var ok1 = parser.parse('{"recovered":"yes\\n1","n":123456789}')
    assert_equal(ok1["recovered"].string_value(), "yes\n1")
    assert_equal(ok1["n"].int_value(), Int64(123456789))


def test_reusable_parser_iterate_ondemand() raises:
    """Reusable `Parser.iterate()` across multiple documents and real corpus."""
    var parser = Parser()

    var s1 = String('{"skip":[1,2,{"nested":"val"}],"keep":"ok"}')
    var d1 = parser.iterate(s1)
    assert_equal(String(d1["keep"].string_span()), "ok")

    var s2 = String('{"a":10,"b":"two\\nlines"}')
    var d2 = parser.iterate(s2)
    assert_equal(d2["a"].as_int(), 10)
    assert_equal(d2["b"].as_string(), "two\nlines")

    # Error in one iterate() does not poison the next iterate() or parse().
    var bad = String('{"skip":"bad\nctrl","k":1}')
    var d_bad = parser.iterate(bad)
    with assert_raises():
        _ = d_bad["k"]

    var s3 = String('{"ok":true}')
    assert_true(parser.iterate(s3)["ok"].as_bool())

    var path = Path("benchmark/datasets/twitter.json")
    if path.exists():
        var raw = path.read_text()
        var root = parser.parse(raw)
        var dom_count = root["search_metadata"]["count"].int_value()
        var od_doc = parser.iterate(raw)
        assert_equal(
            Int64(od_doc["search_metadata"]["count"].as_int()), dom_count
        )


def main() raises:
    print("=" * 60)
    print("test_parser.mojo - CPU loads() tests")
    print("=" * 60)
    print()
    TestSuite.discover_tests[__functions_in_module()]().run()
