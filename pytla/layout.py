"""Layout of TLA+ conjunction and disjunction lists.

The bullets of one list must start in the same column, and an item spanning several
lines must be indented past its bullet, otherwise TLA+ reports a precedence conflict.
"""
from __future__ import annotations


def bullets(op: str, items: list[str], indent: int = 0) -> str:
    pad = " " * indent
    cont = " " * (len(op) + 1)
    lines: list[str] = []
    for item in items:
        first, *rest = item.split("\n")
        lines.append(f"{pad}{op} {first}")
        lines.extend(f"{pad}{cont}{line}" for line in rest)
    return "\n".join(lines)


def conj_list(items: list[str], indent: int = 0) -> str:
    return bullets("/\\", items, indent)


def disj_list(items: list[str], indent: int = 0) -> str:
    return bullets("\\/", items, indent)
