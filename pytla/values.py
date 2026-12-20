"""Python values written as TLA+ expressions."""
from __future__ import annotations

from .errors import PytlaError

FLOAT_ERROR = "TypeError: float values are not supported by pytla; use integers."
NON_ASCII_ERROR = "SyntaxError: non-ASCII escapes are not supported by pytla; use ASCII characters only."

_ESCAPES = {"\n": "\\n", "\t": "\\t", "\r": "\\r", "\f": "\\f", '"': '\\"', "\\": "\\\\"}


def char_literal(ch: str) -> str:
    """A one-character TLA+ string."""
    if ch in _ESCAPES:
        return f'"{_ESCAPES[ch]}"'
    if not (32 <= ord(ch) < 127):
        raise PytlaError(NON_ASCII_ERROR)
    return f'"{ch}"'


def int_literal(n: int) -> str:
    return str(n)


def str_literal(s: str) -> str:
    if not s:
        return "<< >>"
    return "<<" + ", ".join(char_literal(c) for c in s) + ">>"


def seq_literal(items: list[str]) -> str:
    if not items:
        return "<< >>"
    text = "<<" + ", ".join(items) + ">>"
    # TLA+ lexes ">>>>" badly; keep closing brackets apart
    return text.replace(">>>>", ">> >>").replace(">>>>", ">> >>")


def set_literal(items: list[str]) -> str:
    if not items:
        return "{}"
    return "{" + ", ".join(items) + "}"


def dict_literal(pairs: list[tuple[str, str]], bound: str = "k") -> str:
    """A function written as [k \\in {keys} |-> CASE k = key -> value [] ...]."""
    if not pairs:
        return "<< >>"
    keys = set_literal([k for k, _ in pairs])
    if len(pairs) == 1:
        return f"[{bound} \\in {keys} |-> {pairs[0][1]}]"
    arms = " [] ".join(f"{bound} = {k} -> {v}" for k, v in pairs)
    return f"[{bound} \\in {keys} |-> CASE {arms}]"


def python_to_tla(value, bound: str = "k") -> str:
    """The TLA+ form of a Python value (module constants, lookup tables)."""
    if value is None:
        return "PyNone"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return int_literal(value)
    if isinstance(value, float):
        raise PytlaError(FLOAT_ERROR)
    if isinstance(value, str):
        return str_literal(value)
    if isinstance(value, (list, tuple)):
        return seq_literal([python_to_tla(v, bound) for v in value])
    if isinstance(value, (set, frozenset)):
        return set_literal(sorted((python_to_tla(v, bound) for v in value), key=_order))
    if isinstance(value, dict):
        pairs = [(python_to_tla(k, bound), python_to_tla(v, bound)) for k, v in value.items()]
        pairs.sort(key=lambda kv: _order(kv[0]))
        return dict_literal(pairs, bound)
    raise PytlaError(f"TypeError: values of type {type(value).__name__} are not supported by pytla.")


def _order(text: str):
    try:
        return (0, int(text), "")
    except ValueError:
        return (1, 0, text)


def chars_of_value(value, out: set[str]) -> None:
    """Collect every character appearing in strings inside a Python value."""
    if isinstance(value, str):
        out.update(value)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            chars_of_value(v, out)
    elif isinstance(value, dict):
        for k, v in value.items():
            chars_of_value(k, out)
            chars_of_value(v, out)
