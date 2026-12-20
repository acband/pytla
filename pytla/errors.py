"""Exceptions and warnings raised by pytla."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field


class PytlaError(Exception):
    """Base class for every error raised by pytla.

    The message starts with the name of the Python exception that best describes the
    problem, e.g. ``SyntaxError: semicolons are not supported by pytla; ...``.
    """


class TagError(PytlaError):
    """The @tla tag is invalid (missing domain, unknown option, ...)."""


@dataclass
class SourceInfo:
    """Where a function lives, so errors can point at the original source line."""
    path: str
    first_line: int
    lines: list[str] = field(default_factory=list)
    indent: int = 0

    def line_text(self, lineno: int) -> str | None:
        i = lineno - self.first_line
        return self.lines[i].rstrip("\n") if 0 <= i < len(self.lines) else None


class TranslationError(PytlaError):
    """A function cannot be translated; points at the offending source line."""

    def __init__(self, message: str, node: ast.AST | None = None,
                 source: SourceInfo | None = None):
        super().__init__(message)
        self.message = message
        self.node = node
        self.source = source

    def __str__(self) -> str:
        lineno = getattr(self.node, "lineno", None)
        if self.source is None or lineno is None:
            return self.message
        col = getattr(self.node, "col_offset", 0) + self.source.indent
        text = self.source.line_text(lineno)
        head = f"{self.source.path}:{lineno}: {self.message}"
        if text is None:
            return head
        return f"{head}\n    | {text}\n    | {' ' * col}^"
