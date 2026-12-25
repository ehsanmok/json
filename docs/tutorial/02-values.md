---
title: 2. Working with values
section: Tutorial
order: 2
summary: Check types, read scalars safely, look up missing keys, loop, and edit a document.
---

# 2. Working with values

JSON from outside your program may not have the shape you expect. This chapter covers reading a `Value` without guessing, and changing it.

## Three ways to read a scalar

```mojo
from json import loads


def main() raises:
    var user = loads('{"name": "Alice", "age": 30}')

    print(user["age"].int_value())
    print(user["name"].is_int())
    print(user["name"].int_or(-1))

    try:
        _ = user["name"].as_int()
    except e:
        print(e)
```

<!-- output -->
```text
30
False
-1
expected an integer, found string
```

| Reader | Wrong type gives | Use it when |
|---|---|---|
| `int_value()`, `string_value()`, ... | no check: a meaningless result, or a crash | you have already checked the type |
| `as_int()`, `as_string()`, ... | an error naming the type found | the input is not yours |
| `int_or(default)`, ... | your default | a fallback is fine |

The first row is the trap. `int_value()` and its siblings do not look at the type at all, so calling `int_value()` on a parsed string can abort the program with an out-of-bounds assert. Check with `is_int()`, `is_string()` and friends first, or use one of the other two forms.

## Missing keys, membership and loops

```mojo
from json import loads


def main() raises:
    var user = loads('{"name": "Alice", "tags": ["admin", "dev"]}')

    print("age" in user)
    print(Bool(user.get("age")))

    for tag in user["tags"]:
        print(tag.string_value())

    for member in user.items():
        print(member[0], member[1])

    print(user["tags"][-1].string_value())
    print(user["tags"].type_name(), len(user["tags"]))
```

<!-- output -->
```text
False
False
admin
dev
name "Alice"
tags ["admin","dev"]
dev
array 2
```

`user["age"]` raises when the key is absent. `get` returns an `Optional[Value]` instead, and `get(key, default)` returns the default. A `for` loop over an array yields its elements, `items()` yields key and value pairs, and negative indices count from the end.

## Editing

```mojo
from json import Value, dumps, loads


def main() raises:
    var doc = loads('{"user": {"name": "Alice"}}')

    var user = doc["user"]
    user.set("name", Value("Bob"))
    print(dumps(doc))

    doc.set_at("/user/name", Value("Bob"))
    doc.set("active", Value(True))
    print(dumps(doc))
```

<!-- output -->
```text
{"user":{"name":"Alice"}}
{"user":{"name":"Bob"},"active":true}
```

The first edit did not change `doc`. Indexing hands you an independent value, so editing `user` edits a detached copy.

![Editing the value returned by doc["user"] leaves doc unchanged, while set_at with a pointer changes doc](../diagrams/detached-child.excalidraw.svg)

The left path in the diagram is what the first edit did: the change lands in the copy and stops there. The right path is `set_at`, which takes a JSON Pointer from the root and writes into `doc` itself. Chapter 5 covers pointer syntax.

## Building from scratch

```mojo
from json import Value, dumps


def main() raises:
    var scores = Value.array()
    scores.append(Value(95))
    scores.append(Value(87))

    var doc = Value.object()
    doc.set("name", Value("Ada"))
    doc.set("scores", scores^)
    print(dumps(doc))
```

<!-- output -->
```text
{"name":"Ada","scores":[95,87]}
```

`scores^` hands the array over instead of deep-copying it. That matters once the subtrees are large.

Next: [Parsing modes](03-parsing-modes.md).
