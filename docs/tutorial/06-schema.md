---
title: 6. Schema validation
section: Tutorial
order: 6
summary: Check a document against a JSON Schema, read the errors, and compile the schema once for many documents.
---

# 6. Schema validation

Checking shape by hand means many `if` statements. A [JSON Schema](https://json-schema.org/draft/2020-12) states the shape as data, and `json` implements draft 2020-12.

## Validate and read the errors

```mojo
from json import loads, validate


def main() raises:
    var schema = loads(
        '{"type": "object", "required": ["name", "age"],'
        ' "properties": {"age": {"type": "integer", "minimum": 0}}}'
    )
    var result = validate(loads('{"age": -5}'), schema)

    print(result.valid)
    for error in result.errors:
        print("at [" + error.path + "]", error.message)
        print("  rule", error.keyword_location)
```

<!-- output -->
```text
False
at [] the required property 'name' is absent
  rule /required
at [/age] -5 is below the minimum 0
  rule /properties/age/minimum
```

`validate` collects every reason, not only the first. `path` is a JSON Pointer into the document (empty for the root) and `keyword_location` is a pointer into the schema, so you know both what failed and which rule said so. `is_valid` returns only the verdict.

## Compile once

`validate` compiles the schema on every call. For a stream of records, compile it first.

```mojo
from json import Schema, loads


def main() raises:
    var schema = Schema.compile(
        loads('{"type": "object", "required": ["id"]}')
    )

    for text in ['{"id": 1}', '{"name": "x"}', '{"id": 2}']:
        print(schema.is_valid(loads(text)))
```

<!-- output -->
```text
True
False
True
```

![A schema is compiled once, then each document is validated against it](../diagrams/schema.excalidraw.svg)

The dashed arrow in the diagram is the compiled schema being reused. Compiling walks the schema, compiles its patterns and resolves `$ref` once. Validating repeats per document. It also moves errors in the schema itself to compile time, so a bad schema is not reported as a bad document.

## `format` does not fail by default

```mojo
from json import Schema, loads


def main() raises:
    var schema = loads('{"type": "string", "format": "email"}')
    var document = loads('"not an address"')

    print(Schema.compile(schema).is_valid(document))
    print(Schema.compile(schema, assert_format=True).is_valid(document))
```

<!-- output -->
```text
True
False
```

This surprises people and is what the specification says: `format` is an annotation. The result's `format_annotations` records whether each value matched, and `assert_format=True` turns a mismatch into a failure.

Next: [NDJSON and streaming](07-ndjson-and-streaming.md).
