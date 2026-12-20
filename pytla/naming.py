"""Python names as TLA+ names.

A Python name that clashes with TLA+ (a keyword, a standard operator, or a name the
generated module uses itself) gets the prefix ``py_``.
"""
from __future__ import annotations

import re

from .errors import PytlaError

TLA_KEYWORDS = {
    "ASSUME", "ASSUMPTION", "AXIOM", "BOOLEAN", "CASE", "CHOOSE", "CONSTANT", "CONSTANTS",
    "COROLLARY", "DOMAIN", "ELSE", "ENABLED", "EXCEPT", "EXTENDS", "FALSE", "IF", "IN",
    "INSTANCE", "LEMMA", "LET", "LOCAL", "MODULE", "OTHER", "PROPOSITION", "SUBSET", "THEN",
    "THEOREM", "TRUE", "UNCHANGED", "UNION", "VARIABLE", "VARIABLES", "WITH", "LAMBDA",
    "RECURSIVE", "STRING", "NEW", "PROOF", "QED", "OBVIOUS", "OMITTED", "BY", "DEF", "DEFS",
    "HAVE", "TAKE", "WITNESS", "PICK", "USE", "HIDE", "SUFFICES", "STATE", "ACTION",
    "TEMPORAL", "ELSEIF", "LEMMA", "ONLY", "PROVE", "DEFINE",
}

STANDARD_MODULES = {
    "Naturals", "Integers", "Reals", "Sequences", "FiniteSets", "Bags", "TLC", "TLCExt",
}

STDLIB_OPERATORS = {
    "Nat", "Int", "Real", "Infinity", "Seq", "Len", "Append", "Head", "Tail", "SubSeq",
    "SelectSeq", "IsFiniteSet", "Cardinality", "Print", "PrintT", "Assert", "JavaTime",
    "TLCGet", "TLCSet", "Permutations", "SortSeq", "RandomElement", "Any", "ToString",
    "TLCEval",
}

GENERATED = {
    "pc", "vars", "Init", "Next", "Spec", "Done", "Termination", "Procs", "Proc",
    "MutualExclusion", "CriticalLines", "Put", "Remove", "PyNone", "self",
}

_GENERATED_PATTERNS = [
    re.compile(r"^Line\d+"),
    re.compile(r"^\w+_Line\d+"),
    re.compile(r"^(PyCheck|TlaCheck|AssertLine|RaiseLine)\d+$"),
    re.compile(r"^Py[A-Z0-9]"),
    re.compile(r"^finally\d+$"),
    re.compile(r"\w*(Valid|Table|Procs)$"),
]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def reserved_name_error(name: str) -> str:
    return f"NameError: names starting with 'py_' are reserved by pytla; rename '{name}'."


def needs_prefix(name: str) -> bool:
    if name == "_" or name.startswith("_") or name.startswith(("WF_", "SF_")):
        return True
    if name in TLA_KEYWORDS or name in STDLIB_OPERATORS or name in GENERATED:
        return True
    if name in STANDARD_MODULES:
        return True
    return any(p.match(name) for p in _GENERATED_PATTERNS)


def tla_name(name: str) -> str:
    """The TLA+ name of a Python identifier."""
    if name.startswith("py_"):
        raise PytlaError(reserved_name_error(name))
    if not name.isascii() or not _IDENT.match(name):
        raise PytlaError(f"NameError: '{name}' is not a valid TLA+ name; use ASCII letters, "
                         f"digits and '_' only.")
    if needs_prefix(name):
        return "py_" + name
    return name


class Fresh:
    """Bound-variable names that clash with nothing else in the module."""

    def __init__(self, taken: set[str]):
        self.taken = taken

    def __call__(self, hint: str = "e") -> str:
        hint = re.sub(r"[^A-Za-z0-9]", "", hint) or "e"
        if not hint[0].isalpha():
            hint = "e" + hint
        name, i = hint, 1
        while name in self.taken or name in TLA_KEYWORDS or name in STDLIB_OPERATORS:
            i += 1
            name = f"{hint}{i}"
        self.taken.add(name)
        return name
