---
title: 4. Structs and reflection
section: Tutorial
order: 4
summary: Serialize and deserialize your own structs without writing conversion code, and override one type when you need to.
---

# 4. Structs and reflection

Picking fields out of a `Value` by hand gets long. If you know the shape, describe it as a struct and let `json` fill it.

## Struct to JSON and back

```mojo
from json.prelude import *


@fieldwise_init
struct Server(Defaultable, Movable):
    var host: String
    var port: Int
    var tags: List[String]
    var note: Optional[String]

    def __init__(out self):
        self.host = ""
        self.port = 0
        self.tags = List[String]()
        self.note = None


def main() raises:
    var server = Server("edge-1", 8080, ["eu", "prod"], None)
    var text = serialize_json(server)
    print(text)

    var back = deserialize_json[Server](text)
    print(back.host, back.port, len(back.tags), Bool(back.note))

    try:
        _ = deserialize_json[Server]('{"host": "edge-1", "port": "80"}')
    except e:
        print(e)
```

<!-- output -->
```text
{"host":"edge-1","port":8080,"tags":["eu","prod"],"note":null}
edge-1 8080 2 False
field 'port': invalid number
```

There is no mapping code. The field names and types of `Server` are read at compile time, and the generated reader writes straight from the bytes into the fields, without building a `Value` first.

![Reflection serde: the struct definition drives both serialize_json and deserialize_json, and a type mismatch raises](../diagrams/serde.excalidraw.svg)

Read the diagram from the struct outwards: one definition drives both directions. A field whose JSON type does not match raises, and the message names the field.

When bad input is expected, `try_deserialize_json` returns an `Optional` instead of raising.

```mojo
from json.prelude import *


@fieldwise_init
struct Point(Defaultable, Movable):
    var x: Int
    var y: Int

    def __init__(out self):
        self.x = 0
        self.y = 0


def main() raises:
    print(Bool(try_deserialize_json[Point]('{"x": 1, "y": 2}')))
    print(Bool(try_deserialize_json[Point]("not json")))
```

<!-- output -->
```text
True
False
```

## Overriding one type

Reflection writes a struct as an object. When a type should look different on the wire, implement `JsonSerializable` (and `JsonDeserializable` for the other direction). Structs that contain it keep using reflection for everything else.

```mojo
from json import Value
from json.prelude import *


@fieldwise_init
struct Celsius(Defaultable, JsonDeserializable, JsonSerializable, Movable):
    var degrees: Int

    def __init__(out self):
        self.degrees = 0

    def to_json_value(self) raises -> Value:
        return Value(String(self.degrees) + "C")

    @staticmethod
    def from_json_value(json: Value) raises -> Self:
        var text = json.as_string()
        return Self(Int(text.removesuffix("C")))


@fieldwise_init
struct Reading(Defaultable, Movable):
    var room: String
    var temperature: Celsius

    def __init__(out self):
        self.room = ""
        self.temperature = Celsius()


def main() raises:
    var text = serialize_json(Reading("lab", Celsius(21)))
    print(text)
    print(deserialize_json[Reading](text).temperature.degrees)
```

<!-- output -->
```text
{"room":"lab","temperature":"21C"}
21
```

For string fields that borrow from the input instead of allocating, see `BorrowedStr` in [Reflection & Zero-Copy Serde](../guides/serde.md), which also lists the supported field types.

Next: [Pointer, path and patch](05-pointer-path-patch.md).
