---
title: 7. NDJSON and streaming
section: Tutorial
order: 7
summary: Read and write one JSON value per line, and process a file without loading all of it.
---

# 7. NDJSON and streaming

Logs and exports often hold one JSON value per line (NDJSON). Each line parses on its own, so you never need the whole file as one document.

## Lines in memory

```mojo
from json import dumps, loads


def main() raises:
    var text = '{"id": 1, "ms": 12}\n{"id": 2, "ms": 48}\n'
    var records = loads[format="ndjson"](text)

    print(len(records))
    for record in records:
        print(record["id"].int_value(), record["ms"].int_value())

    print(dumps[format="ndjson"](records))
```

<!-- output -->
```text
2
1 12
2 48
{"id":1,"ms":12}
{"id":2,"ms":48}
```

`format="ndjson"` changes the return type to `List[Value]`. Blank lines are skipped. `load[format="ndjson"](path)` does the same for a file.

## A file, one record at a time

```mojo
from std.os import remove
from json import load


def main() raises:
    var out = open("tutorial_events.ndjson", "w")
    out.write('{"level": "info"}\n{"level": "error"}\n{"level": "error"}\n')
    out^.close()

    var stream = load[streaming=True]("tutorial_events.ndjson")
    var errors = 0
    while stream.has_next():
        if stream.next()["level"].string_value() == "error":
            errors += 1
    stream.close()

    print(errors)
    remove("tutorial_events.ndjson")
```

<!-- output -->
```text
2
```

![The stream reads a chunk into a buffer, takes one line, parses it into a Value, and repeats until the file ends](../diagrams/streaming.excalidraw.svg)

The loop in the diagram is what `has_next` and `next` do: read a chunk when the buffer has no full line, cut one line off, parse it. Only the current chunk and record are held, not the file.

A file that is one large top-level array can be streamed element by element with `stream_json_array`.

```mojo
from std.os import remove
from json.streaming import stream_json_array


def main() raises:
    var out = open("tutorial_users.json", "w")
    out.write('[{"name": "Ada"}, {"name": "Linus"}]')
    out^.close()

    var users = stream_json_array("tutorial_users.json")
    while users.has_next():
        print(users.next()["name"].string_value())
    users.close()

    remove("tutorial_users.json")
```

<!-- output -->
```text
Ada
Linus
```

## Without building values

When you need a field or two from each line, `on_demand_ndjson` reads them straight from the text.

```mojo
from json import on_demand_ndjson


def main() raises:
    var text = String('{"ms": 12}\n\n{"ms": 48}\n')

    var total = 0.0
    for line in on_demand_ndjson(text):
        total += line["ms"].as_float()
    print(total)
```

<!-- output -->
```text
60.0
```

## Where to go from here

You have covered the everyday API. The [On-Demand & Reusable Parser](../guides/ondemand-and-parser.md) and [Reflection & Zero-Copy Serde](../guides/serde.md) guides go further on speed, [Architecture](../architecture.md) explains the tape all of this is built on, and the [API reference](https://ehsanmok.github.io/json/json/index.html) lists every method.
