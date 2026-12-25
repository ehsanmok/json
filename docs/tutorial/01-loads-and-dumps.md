---
title: 1. Parse and print JSON
section: Tutorial
order: 1
summary: Turn JSON text into a Value with loads, turn it back with dumps, and read the error when the text is wrong.
---

# 1. Parse and print JSON

You have JSON text and want to read from it, or you have data and want JSON text back. `loads` and `dumps` do those two jobs, and they are named after Python's.

## A round trip

```mojo
from json import dumps, loads


def main() raises:
    var data = loads('{"name": "Alice", "scores": [95, 87, 92]}')

    print(data["name"].string_value())
    print(data["scores"][0].int_value())
    print(dumps(data))
    print(dumps(data, indent="  "))
```

<!-- output -->
```text
Alice
95
{"name":"Alice","scores":[95,87,92]}
{
  "name": "Alice",
  "scores": [
    95,
    87,
    92
  ]
}
```

`loads` parses the text into a `Value`, which stands for any JSON value: null, bool, number, string, array or object. Square brackets step into it, by key for an object and by position for an array. `dumps` writes a `Value` out again, compact by default and indented when you pass `indent`.

![JSON text goes through loads into a Value, and dumps turns a Value back into text](../diagrams/round-trip.excalidraw.svg)

The diagram is the whole model for the next few chapters. Everything between the two calls works on the `Value`, so the spacing of the input does not survive: `dumps` writes the value, not the text it came from.

## When the text is wrong

`loads` raises on anything that is not valid JSON. The message says where.

```mojo
from json import loads


def main() raises:
    try:
        _ = loads('{"name": "Alice",}')
    except e:
        print(e)
```

<!-- output -->
```text
JSON parse error at line 1, column 17 (offset 16): trailing comma in object
  Near: {"name": "Alice",}
```

The trailing comma is legal in JavaScript and not in JSON ([RFC 8259](https://datatracker.ietf.org/doc/html/rfc8259)). If your files have them on purpose, [chapter 3](03-parsing-modes.md) shows how to allow them.

## Files

`load` and `dump` are the same pair for files.

```mojo
from std.os import remove
from json import dump, load, loads


def main() raises:
    var data = loads('{"name": "Alice"}')

    var out = open("tutorial_config.json", "w")
    dump(data, out)
    out^.close()

    var back = load("tutorial_config.json")
    print(back == data)
    remove("tutorial_config.json")
```

<!-- output -->
```text
True
```

`==` compares structure, not text, so member order and spacing make no difference.

## Move the input when you are done with it

`loads` takes its `String` by value, because the parsed document owns its input. If you no longer need the string, pass it with `^` to move it instead of copying it.

Next: [Working with values](02-values.md).
