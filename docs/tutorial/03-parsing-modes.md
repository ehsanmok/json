---
title: 3. Parsing modes
section: Tutorial
order: 3
summary: Make the parser stricter or more lenient, then pick how to read the result when speed matters.
---

# 3. Parsing modes

Two separate choices hide under "how should this be parsed": which text is accepted, and what you get back. The first is `ParserConfig`, the second is which function you call.

## Which text is accepted

```mojo
from json import ParserConfig, dumps, loads


def main() raises:
    var text = '{"port": 80, /* dev only */ "debug": true,}'

    var lenient = ParserConfig(allow_comments=True, allow_trailing_comma=True)
    print(dumps(loads(text, lenient)))

    var twice = '{"id": 1, "id": 2}'
    print(dumps(loads(twice)))
    try:
        _ = loads(twice, ParserConfig.interoperable())
    except e:
        print(e)

    try:
        _ = loads("[[[1]]]", ParserConfig(max_depth=2))
    except e:
        print(e)
```

<!-- output -->
```text
{"port":80,"debug":true}
{"id":1,"id":2}
I-JSON (RFC 7493 section 2.1): the member name 'id' appears more than once in the same object
JSON parse error at line 1, column 3 (offset 2): JSON exceeds maximum depth of 2
  Near: [[[1]]]
```

The default is strict RFC 8259, which accepts duplicate keys. `ParserConfig.interoperable()` narrows it to I-JSON ([RFC 7493](https://datatracker.ietf.org/doc/html/rfc7493)): no duplicate object keys and no unpaired surrogates. `max_depth` bounds nesting, which is worth setting for input you do not control; `0`, the default, means no limit.

`SerializerConfig` is the matching set of switches for output.

```mojo
from json import SerializerConfig, dumps, loads


def main() raises:
    var data = loads('{"b": "café", "a": 1}')
    print(dumps(data, SerializerConfig(sort_keys=True, escape_unicode=True)))
```

<!-- output -->
```text
{"a":1,"b":"caf\u00e9"}
```

## What you get back

`loads` builds a `Value` that you can keep, edit and query. Three other entry points do less work and give you less.

![Decision: to edit or query use loads, to read the whole document use parse_document, to read a few fields use on_demand](../diagrams/read-modes.excalidraw.svg)

Start at the top of the diagram and take the first "yes". Most programs stop at `loads`. The other two boxes are for hot loops that only read.

```mojo
from json import loads, on_demand, parse_document


def main() raises:
    var text = String('{"meta": {"env": "prod"}, "ids": [3, 5, 8]}')

    var value = loads(text)
    print(value["meta"]["env"].string_value())

    var document = parse_document(text)
    var total = Int64(0)
    for item in document.root_ref()["ids"]:
        total += item.int_value()
    print(total)

    var lazy = on_demand(text)
    print(lazy.at("/meta/env").as_string())
```

<!-- output -->
```text
prod
16
prod
```

- `parse_document` returns a `Document`. Its `root_ref()` is a `ValueRef` that borrows the document, so walking it copies nothing.
- `on_demand` builds no document at all. It indexes the text and reads only what you ask for, so parts you skip are checked less strictly. Call `validate()` on it when you need the whole input checked.

If you parse many documents in a loop, a `Parser` reuses its buffers between calls. [On-Demand & Reusable Parser](../guides/ondemand-and-parser.md) covers it, along with exactly what on-demand validation checks. Measured numbers are on the [Performance](../performance.md) page.

## Common mistake

`ValueRef` and on-demand values borrow. The `Document` or `String` they read from has to outlive them.

Next: [Structs and reflection](04-reflection.md).
