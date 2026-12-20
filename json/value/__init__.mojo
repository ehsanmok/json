# json - `Value` package
#
# The split isolates pure string utilities (`raw_ops.mojo`) from the
# type itself (`value.mojo`):
#   - `node.mojo`      : the owned, mutable `OwnedValue` tree node.
#   - `value.mojo`     : `Value`, holding either a tape-backed view over
#       a `Document` or an owned `OwnedValue` tree.
#   - `owned.mojo`     : conversion between the two, plus the
#       JSON-Pointer mutation walk.
#   - `raw_ops.mojo`   : pure JSON byte-level helpers shared with the
#       lazy parser.
#
# Public re-exports below are the cross-module surface that other
# subpackages (patch, jsonpath, schema, serialize, reflection, lazy)
# build against.

from .value import (
    Value,
    ValueRef,
    ValueRefArrayIter,
    ValueRefItemsIter,
    Null,
    ValueArrayIter,
    ValueItemsIter,
    ValueKeysIter,
    ValueValuesIter,
    make_view_value,
    write_value,
)
from .raw_ops import (
    _extract_field_value,
    _extract_array_element,
    _parse_json_pointer,
)
from .node import (
    OwnedValue,
    OWNED_NULL,
    OWNED_BOOL,
    OWNED_INT,
    OWNED_UINT,
    OWNED_FLOAT,
    OWNED_STRING,
    OWNED_ARRAY,
    OWNED_OBJECT,
)
from .owned import (
    ArrayIndexMap,
    _value_to_owned,
    _owned_to_json,
    _set_at_pointer,
)
