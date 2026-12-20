# cuJSON Types - Data structures for JSON parsing
from std.collections import List


struct JSONInput(Movable):
    """Input structure for JSON data."""

    var data: List[UInt8]

    def __init__(out self, data: List[UInt8]):
        self.data = data.copy()


struct JSONResult(Movable):
    """Result structure containing parsed JSON information.

    - structural: Array containing byte positions of all JSON structural characters
    - pair_pos: Array storing the closing structural character's index for each opening
    - depth: Maximum nesting depth encountered in the parsed JSON
    """

    var structural: List[Int32]
    var pair_pos: List[Int32]
    var depth: Int
    var file_size: Int

    def __init__(out self):
        self.structural = List[Int32]()
        self.pair_pos = List[Int32]()
        self.depth = 0
        self.file_size = 0

    def total_result_size(self) -> Int:
        return len(self.structural)


# Structural character constants
comptime CHAR_OPEN_BRACE: UInt8 = 0x7B  # '{'
comptime CHAR_CLOSE_BRACE: UInt8 = 0x7D  # '}'
comptime CHAR_OPEN_BRACKET: UInt8 = 0x5B  # '['
comptime CHAR_CLOSE_BRACKET: UInt8 = 0x5D  # ']'
comptime CHAR_COLON: UInt8 = 0x3A  # ':'
comptime CHAR_COMMA: UInt8 = 0x2C  # ','
comptime CHAR_QUOTE: UInt8 = 0x22  # '"'
comptime CHAR_BACKSLASH: UInt8 = 0x5C  # '\'
comptime CHAR_NEWLINE: UInt8 = 0x0A  # '\n'
