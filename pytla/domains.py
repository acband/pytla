"""Parameter domains: the finite sets of inputs TLC checks.

Notation: a tuple is a range with both ends included, a list is an explicit set of
values.  ``Int(1, 4)`` and ``Int((1, 4))`` are 1..4, ``Int([1, 4])`` is 1 or 4;
``len=(0, 3)`` is any length from 0 to 3, ``len=[2, 4]`` is length 2 or 4.
"""
from __future__ import annotations

import itertools
from math import comb
from typing import Iterator

from .errors import TagError
from .types import BOOL, INT, STR, T, dict_of, list_of, set_of
from .values import char_literal


def _choices(spec, what: str) -> list[int]:
    """Expand a range tuple or explicit list of integers."""
    if isinstance(spec, tuple):
        if len(spec) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in spec):
            raise TagError(f"TypeError: a {what} range must be a tuple of two integers (lo, hi).")
        lo, hi = spec
        if lo > hi:
            raise TagError(f"ValueError: empty {what} range ({lo}, {hi}).")
        return list(range(lo, hi + 1))
    if isinstance(spec, list):
        if not spec or not all(isinstance(v, int) and not isinstance(v, bool) for v in spec):
            raise TagError(f"TypeError: an explicit {what} list must hold integers.")
        return sorted(set(spec))
    raise TagError(f"TypeError: a {what} must be a tuple (lo, hi) or a list of values.")


def _set_text(spec, values: list[int]) -> str:
    if isinstance(spec, tuple):
        lo, hi = spec
        lo_text = f"({lo})" if lo < 0 else str(lo)
        hi_text = f"({hi})" if hi < 0 else str(hi)
        return f"{lo_text}..{hi_text}"
    return "{" + ", ".join(str(v) for v in values) + "}"


class Definitions:
    """Collects `name == expression` lines for the Valid sets of one parameter."""

    def __init__(self):
        self.lines: list[tuple[str, str]] = []

    def add(self, name: str, text: str) -> str:
        self.lines.append((name, text))
        return name


class Domain:
    type: T

    def size(self) -> int:
        raise NotImplementedError

    def values(self) -> Iterator:
        raise NotImplementedError

    def define(self, prefix: str, defs: Definitions) -> str:
        """Add the definitions for this domain under `prefix`; return the TLA+ set."""
        raise NotImplementedError

    def chars(self) -> set[str]:
        return set()


class Int(Domain):
    """Integers: ``Int(lo, hi)``, ``Int((lo, hi))`` or ``Int([a, b, ...])``."""

    def __init__(self, *spec):
        if len(spec) == 2:
            spec = (tuple(spec),)
        if len(spec) != 1:
            raise TagError("TypeError: Int() takes a range (lo, hi) or a list of values.")
        self.spec = spec[0]
        self.choices = _choices(self.spec, "Int")
        self.type = INT

    def size(self):
        return len(self.choices)

    def values(self):
        return iter(self.choices)

    def define(self, prefix, defs):
        return defs.add(f"{prefix}Valid", _set_text(self.spec, self.choices))

    def __repr__(self):
        return f"Int({self.spec!r})"


class Bool(Domain):
    """``False`` and ``True``."""

    def __init__(self):
        self.type = BOOL

    def size(self):
        return 2

    def values(self):
        return iter([False, True])

    def define(self, prefix, defs):
        return "BOOLEAN"

    def __repr__(self):
        return "Bool()"


class _Sized(Domain):
    def _lengths(self, len_spec, what):
        if len_spec is None:
            raise TagError(f"TypeError: {what}() needs a len= range, e.g. len=(0, 3).")
        return _choices(len_spec, "len")


class Str(_Sized):
    """Strings over an alphabet: ``Str("ab", len=(0, 3))``."""

    def __init__(self, alphabet: str, len=None):
        if not isinstance(alphabet, str) or not alphabet:
            raise TagError("TypeError: Str() needs a non-empty alphabet string.")
        self.alphabet = sorted(set(alphabet))
        for ch in self.alphabet:
            char_literal(ch)
        self.len_spec = len
        self.lengths = self._lengths(len, "Str")
        self.type = STR

    def size(self):
        return sum(builtins_len(self.alphabet) ** n for n in self.lengths)

    def values(self):
        for n in self.lengths:
            for combo in itertools.product(self.alphabet, repeat=n):
                yield "".join(combo)

    def define(self, prefix, defs):
        chars = defs.add(f"{prefix}ValValid",
                         "{" + ", ".join(char_literal(c) for c in self.alphabet) + "}")
        lens = defs.add(f"{prefix}LenValid", _set_text(self.len_spec, self.lengths))
        return defs.add(f"{prefix}Valid", f"UNION {{[1..n -> {chars}] : n \\in {lens}}}")

    def chars(self):
        return set(self.alphabet)

    def __repr__(self):
        return f"Str({''.join(self.alphabet)!r}, len={self.len_spec!r})"


class List(_Sized):
    """Lists: ``List(Int(1, 3), len=(0, 4))``."""
    kind = "List"

    def __init__(self, elem: Domain, len=None):
        self.elem = as_domain(elem)
        self.len_spec = len
        self.lengths = self._lengths(len, self.kind)
        self.type = list_of(self.elem.type)

    def size(self):
        return sum(self.elem.size() ** n for n in self.lengths)

    def values(self):
        for n in self.lengths:
            for combo in itertools.product(list(self.elem.values()), repeat=n):
                yield self._make(combo)

    def _make(self, combo):
        return [_fresh(v) for v in combo]

    def define(self, prefix, defs):
        elem = self.elem.define(f"{prefix}Val", defs)
        lens = defs.add(f"{prefix}LenValid", _set_text(self.len_spec, self.lengths))
        return defs.add(f"{prefix}Valid", f"UNION {{[1..n -> {elem}] : n \\in {lens}}}")

    def chars(self):
        return self.elem.chars()

    def __repr__(self):
        return f"{self.kind}({self.elem!r}, len={self.len_spec!r})"


class Tuple(List):
    """Tuples, declared exactly like lists: ``Tuple(Int(0, 2), len=(2, 2))``."""
    kind = "Tuple"

    def __init__(self, elem: Domain, len=None):
        super().__init__(elem, len)
        self.type = T("tuple", self.elem.type)

    def _make(self, combo):
        return tuple(_fresh(v) for v in combo)


class Set(Domain):
    """Sets: ``Set(Int(1, 4), len=(0, 2))``; without len, every subset."""

    def __init__(self, elem: Domain, len=None):
        self.elem = as_domain(elem)
        self.len_spec = len
        n = self.elem.size()
        self.lengths = [k for k in _choices(len, "len") if k <= n] if len is not None \
            else list(range(n + 1))
        self.type = set_of(self.elem.type)

    def size(self):
        n = self.elem.size()
        return sum(comb(n, k) for k in self.lengths)

    def values(self):
        pool = list(self.elem.values())
        for k in self.lengths:
            for combo in itertools.combinations(range(builtins_len(pool)), k):
                yield {_hashable(pool[i]) for i in combo}

    def define(self, prefix, defs):
        elem = self.elem.define(f"{prefix}Val", defs)
        if self.len_spec is None:
            return defs.add(f"{prefix}Valid", f"SUBSET {elem}")
        lens = defs.add(f"{prefix}LenValid", _set_text(self.len_spec, self.lengths))
        return defs.add(f"{prefix}Valid",
                        f"{{S \\in SUBSET {elem} : Cardinality(S) \\in {lens}}}")

    def chars(self):
        return self.elem.chars()

    def __repr__(self):
        return f"Set({self.elem!r}, len={self.len_spec!r})"


class Dict(Domain):
    """Dicts: ``Dict(keys=Str("ab", len=(1, 1)), values=Int(0, 2), len=(0, 2))``.

    ``len`` is the number of keys present; without it, any number of keys.
    """

    def __init__(self, keys: Domain, values: Domain, len=None):
        self.keys = as_domain(keys)
        self.vals = as_domain(values)
        self.len_spec = len
        n = self.keys.size()
        self.lengths = [k for k in _choices(len, "len") if k <= n] if len is not None \
            else list(range(n + 1))
        self.type = dict_of(self.keys.type, self.vals.type)

    def size(self):
        n, v = self.keys.size(), self.vals.size()
        return sum(comb(n, k) * v ** k for k in self.lengths)

    def values(self):
        keys = list(self.keys.values())
        vals = list(self.vals.values())
        for k in self.lengths:
            for chosen in itertools.combinations(range(builtins_len(keys)), k):
                for picked in itertools.product(range(builtins_len(vals)), repeat=k):
                    yield {_hashable(keys[i]): _fresh(vals[j]) for i, j in zip(chosen, picked)}

    def define(self, prefix, defs):
        keys = self.keys.define(f"{prefix}Key", defs)
        vals = self.vals.define(f"{prefix}Val", defs)
        lens = defs.add(f"{prefix}LenValid", _set_text(self.len_spec, self.lengths)
                        if self.len_spec is not None else f"0..{self.keys.size()}")
        return defs.add(f"{prefix}Valid",
                        f"UNION {{[K -> {vals}] : K \\in {{S \\in SUBSET {keys} : "
                        f"Cardinality(S) \\in {lens}}}}}")

    def chars(self):
        return self.keys.chars() | self.vals.chars()

    def __repr__(self):
        return f"Dict(keys={self.keys!r}, values={self.vals!r}, len={self.len_spec!r})"


builtins_len = len


def _fresh(value):
    if isinstance(value, list):
        return [_fresh(v) for v in value]
    if isinstance(value, set):
        return set(value)
    if isinstance(value, dict):
        return {k: _fresh(v) for k, v in value.items()}
    return value


def _hashable(value):
    if isinstance(value, list):
        raise TagError("TypeError: unhashable type: 'list'")
    if isinstance(value, set):
        return frozenset(value)
    if isinstance(value, dict):
        raise TagError("TypeError: unhashable type: 'dict'")
    return value


def as_domain(value) -> Domain:
    if isinstance(value, Domain):
        return value
    if isinstance(value, type) and issubclass(value, Domain):
        raise TagError(f"TypeError: write {value.__name__}(...) with its arguments in a domain.")
    raise TagError(f"TypeError: {value!r} is not a pytla domain; use Int, Bool, Str, List, "
                   f"Tuple, Set or Dict.")
