"""Static types of Python values, as far as pytla needs them."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class T:
    kind: str                       # int bool str list tuple set dict none unknown
    elem: "T | None" = None         # element of list/tuple/set, value of dict
    key: "T | None" = None          # key of dict
    items: "tuple[T, ...] | None" = None   # positions of a fixed-length tuple

    def __str__(self) -> str:
        return PY_NAMES.get(self.kind, self.kind)

    @property
    def is_seq(self) -> bool:
        return self.kind in ("str", "list", "tuple")

    @property
    def known(self) -> bool:
        return self.kind not in ("unknown", "none")

    def element(self) -> "T":
        """Type of one element when iterating or indexing."""
        if self.kind == "str":
            return STR
        if self.kind == "tuple" and self.items is not None:
            kinds = {t for t in self.items}
            if len(kinds) == 1:
                return self.items[0]
            return UNKNOWN
        if self.kind == "dict":
            return self.key or UNKNOWN
        return self.elem or UNKNOWN

    def at(self, index: int | None) -> "T":
        if self.kind == "tuple" and self.items is not None and index is not None:
            if -len(self.items) <= index < len(self.items):
                return self.items[index]
        if self.kind == "dict":
            return self.elem or UNKNOWN
        return self.element()


PY_NAMES = {"none": "NoneType"}

INT = T("int")
BOOL = T("bool")
STR = T("str")
NONE = T("none")
UNKNOWN = T("unknown")


def list_of(elem: T | None) -> T:
    return T("list", elem or UNKNOWN)


def tuple_of(items: list[T]) -> T:
    return T("tuple", unify(items), items=tuple(items))


def set_of(elem: T | None) -> T:
    return T("set", elem or UNKNOWN)


def dict_of(key: T | None, value: T | None) -> T:
    return T("dict", value or UNKNOWN, key or UNKNOWN)


def unify(types: list[T]) -> T:
    """The common type of several values (unknown if they disagree)."""
    known = [t for t in types if t.known]
    if not known:
        return UNKNOWN
    first = known[0]
    for t in known[1:]:
        if t.kind != first.kind:
            return UNKNOWN
    if first.kind in ("list", "set", "tuple"):
        elem = unify([t.elem for t in known if t.elem is not None])
        if first.kind == "tuple":
            return T("tuple", elem)
        return T(first.kind, elem)
    if first.kind == "dict":
        return T("dict", unify([t.elem for t in known if t.elem]),
                 unify([t.key for t in known if t.key]))
    return first


def type_of_value(value) -> T:
    """Type of a Python value (module-level constants, domain values)."""
    if value is None:
        return NONE
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return INT
    if isinstance(value, str):
        return STR
    if isinstance(value, list):
        return list_of(unify([type_of_value(v) for v in value]))
    if isinstance(value, tuple):
        return tuple_of([type_of_value(v) for v in value])
    if isinstance(value, (set, frozenset)):
        return set_of(unify([type_of_value(v) for v in value]))
    if isinstance(value, dict):
        return dict_of(unify([type_of_value(k) for k in value]),
                       unify([type_of_value(v) for v in value.values()]))
    return UNKNOWN


def default_tla(t: T) -> str:
    """Initial value of a local of type t."""
    return {"int": "0", "bool": "FALSE", "str": "<< >>", "list": "<< >>",
            "tuple": "<< >>", "dict": "<< >>", "set": "{}", "none": "PyNone"}.get(t.kind, "0")


def comparable(a: T, b: T) -> bool:
    """Whether TLC can compare values of these types without a type error."""
    if not a.known or not b.known:
        return True
    seqs = ("list", "tuple")
    if a.kind in seqs and b.kind in seqs:
        return True
    return a.kind == b.kind
