---
title: 5. Pointer, path and patch
section: Tutorial
order: 5
summary: Address one value with JSON Pointer, select many with JSONPath, and change documents with JSON Patch or Merge Patch.
---

# 5. Pointer, path and patch

Chained indexing works when you write the path in code. When the path is data, or you want every match, or a change has to be sent to someone else, JSON has standards for each.

## JSON Pointer: one location

```mojo
from json import loads


def main() raises:
    var doc = loads('{"books": [{"title": "Dune"}], "a/b": 1}')

    print(doc.at("/books/0/title").string_value())
    print(doc.at("/a~1b").int_value())
    print(Bool(doc.try_at("/books/9")))
```

<!-- output -->
```text
Dune
1
False
```

A pointer ([RFC 6901](https://datatracker.ietf.org/doc/html/rfc6901)) is a list of keys and indices joined with `/`. A `/` inside a key is written `~1`, and a `~` is written `~0`. `at` raises when nothing is there, `try_at` returns an empty `Optional`.

## JSONPath: every match

```mojo
from json import JSONPath, jsonpath_query, loads


def main() raises:
    var doc = loads(
        '{"books": [{"title": "Dune", "price": 9},'
        ' {"title": "Emma", "price": 25}]}'
    )

    for title in jsonpath_query(doc, "$.books[*].title"):
        print(title.string_value())

    var expensive = JSONPath.compile("$.books[?@.price>10]")
    for path in expensive.paths(doc):
        print(path)
```

<!-- output -->
```text
Dune
Emma
$['books'][1]
```

A path ([RFC 9535](https://datatracker.ietf.org/doc/html/rfc9535)) can select any number of nodes, so a query returns a list. `jsonpath_one` returns the first match and raises when there is none. `JSONPath.compile` parses the query once, for running it against many documents.

The strings from `paths` are JSONPath's normalized paths, not JSON Pointers. Do not pass them to `at`.

## JSON Patch: a list of operations

```mojo
from json import apply_patch, dumps, loads


def main() raises:
    var doc = loads('{"version": 1, "name": "api"}')
    var patch = loads(
        '[{"op": "test", "path": "/version", "value": 1},'
        ' {"op": "replace", "path": "/version", "value": 2},'
        ' {"op": "add", "path": "/live", "value": true}]'
    )
    print(dumps(apply_patch(doc, patch)))
    print(dumps(doc))

    var stale = loads('[{"op": "test", "path": "/version", "value": 7}]')
    try:
        _ = apply_patch(doc, stale)
    except e:
        print(e)
```

<!-- output -->
```text
{"version":2,"name":"api","live":true}
{"version":1,"name":"api"}
JSON Patch operation 0 failed: test failed: value at '/version' does not match
```

A patch ([RFC 6902](https://datatracker.ietf.org/doc/html/rfc6902)) applies completely or not at all.

![apply_patch runs each operation on a copy; any failure raises and the original stays unchanged](../diagrams/patch.excalidraw.svg)

Follow the diagram's loop: every operation works on a new result, never on your document. The first one that fails leaves through the red box, and the partial result is dropped. That is why `test` as the first operation works as a version check.

## Merge Patch: a partial document

```mojo
from json import create_merge_patch, dumps, loads, merge_patch


def main() raises:
    var user = loads('{"name": "Alice", "city": "Oslo", "age": 30}')
    var update = loads('{"age": 31, "city": null}')
    var after = merge_patch(user, update)

    print(dumps(after))
    print(dumps(create_merge_patch(user, after)))
```

<!-- output -->
```text
{"name":"Alice","age":31}
{"city":null,"age":31}
```

A merge patch ([RFC 7396](https://datatracker.ietf.org/doc/html/rfc7396)) looks like the document itself. Members are merged, and `null` removes a key. The limit follows from that: a merge patch cannot set a member to `null`, and it replaces an array as a whole. Use JSON Patch for either.

Next: [Schema validation](06-schema.md).
