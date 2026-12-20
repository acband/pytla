"""The @tla tag.

    @tla(a=Int(0, 12), b=Int(0, 12), py_checks=["a >= 0"], standard_checks=["termination"])
    def gcd(a, b): ...

The tag leaves the function unchanged and callable; it records the domains and checks
in ``func.__tla__`` and registers the function so ``pytla`` finds it after importing
the file.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Callable

from .domains import Domain, as_domain
from .errors import TagError

OPTIONS = ("filters", "py_checks", "tla_checks", "standard_checks", "domains")


@dataclass
class Check:
    condition: str
    lines: list[int] | None = None     # None: every state


@dataclass
class MutexCheck:
    others: list[str]
    critical: list[int]


@dataclass
class TlaSpec:
    name: str
    domains: dict[str, Domain]
    filters: list[str] = field(default_factory=list)
    py_checks: list[Check] = field(default_factory=list)
    tla_checks: list[Check] = field(default_factory=list)
    termination: bool = False
    mutex: MutexCheck | None = None
    has_pid: bool = False


_REGISTRY: list[Callable] = []


def registered_functions() -> list[Callable]:
    return list(_REGISTRY)


def clear_registry() -> None:
    _REGISTRY.clear()


def expand_lines(spec, where: str) -> list[int]:
    """(3, 5) is lines 3..5, [3, 5] is lines 3 and 5."""
    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)
    if isinstance(spec, tuple) and len(spec) == 2 and all(is_int(v) for v in spec):
        lo, hi = spec
        if lo > hi:
            raise TagError(f"ValueError: {where}: empty line range ({lo}, {hi}).")
        return list(range(lo, hi + 1))
    if isinstance(spec, list) and spec and all(is_int(v) for v in spec):
        return sorted(set(spec))
    raise TagError(f"TypeError: {where}: lines must be a tuple (first, last) or a list of "
                   f"line numbers.")


def _checks(entries, option: str, fname: str) -> list[Check]:
    if entries is None:
        return []
    if isinstance(entries, (str, tuple)):
        entries = [entries]
    out = []
    for entry in entries:
        if isinstance(entry, str):
            out.append(Check(entry))
        elif isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
            out.append(Check(entry[0], expand_lines(entry[1], f"@tla on {fname}, {option}")))
        else:
            raise TagError(f"TypeError: @tla on {fname}: each {option} entry must be a "
                           f"condition string or a (condition, lines) pair.")
    return out


def _standard(entries, fname: str) -> tuple[bool, MutexCheck | None]:
    termination, mutex = False, None
    for entry in entries or []:
        if entry == "termination":
            termination = True
        elif (isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], list)
              and entry[0] and all(isinstance(n, str) for n in entry[0])):
            if mutex is not None:
                raise TagError(f"ValueError: @tla on {fname}: only one mutual exclusion "
                               f"check is allowed per function.")
            mutex = MutexCheck(list(entry[0]),
                               expand_lines(entry[1], f"@tla on {fname}, standard_checks"))
        else:
            raise TagError(f"ValueError: @tla on {fname}: unknown standard check {entry!r}; "
                           f"use 'termination' or (['other_function', ...], critical_lines).")
    return termination, mutex


def tla(func: Callable | None = None, *, filters=None, py_checks=None, tla_checks=None,
        standard_checks=None, domains: dict | None = None, **param_domains):
    """Tag a function for translation to TLA+.

    Every parameter needs a domain, given as a keyword argument named after it (or in
    ``domains={...}`` when a parameter shares its name with an option).
    """
    def decorate(f: Callable) -> Callable:
        fname = f.__name__
        sig = inspect.signature(f)
        all_domains = dict(domains or {})
        for name, dom in param_domains.items():
            if name in all_domains:
                raise TagError(f"TypeError: @tla on {fname}: two domains given for '{name}'.")
            all_domains[name] = dom
        termination, mutex = _standard(standard_checks, fname)
        params = []
        for p in sig.parameters.values():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise TagError(f"TypeError: @tla on {fname}: *args and **kwargs are not "
                               f"supported by pytla.")
            params.append(p.name)
        for name in all_domains:
            if name not in params:
                raise TagError(f"TypeError: @tla on {fname}: '{name}' is not a parameter "
                               f"of {fname}.")
        ordered: dict[str, Domain] = {}
        has_pid = False
        for name in params:
            if name == "pid":
                if mutex is None:
                    raise TagError(f"NameError: 'pid' is reserved by pytla for the process "
                                   f"number of a mutual exclusion check; rename it in {fname}.")
                has_pid = True
                continue
            if name not in all_domains:
                raise TagError(f"TypeError: @tla on {fname}: no domain given for "
                               f"parameter '{name}'.")
            ordered[name] = as_domain(all_domains[name])
        if isinstance(filters, str):
            filter_list = [filters]
        else:
            filter_list = list(filters or [])
        if not all(isinstance(x, str) for x in filter_list):
            raise TagError(f"TypeError: @tla on {fname}: filters must be TLA+ strings.")
        f.__tla__ = TlaSpec(
            name=fname, domains=ordered, filters=filter_list,
            py_checks=_checks(py_checks, "py_checks", fname),
            tla_checks=_checks(tla_checks, "tla_checks", fname),
            termination=termination, mutex=mutex, has_pid=has_pid)
        _REGISTRY.append(f)
        return f

    if func is not None:
        return decorate(func)
    return decorate
