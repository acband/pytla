"""Python expressions to TLA+.

An expression is translated along every evaluation path it can take.  Most expressions
have one path.  A mutation that only happens on some paths (``not s or s.pop()``) or an
operation inside a ``try`` that can raise splits the evaluation into several paths,
each with its own conditions, effects (new values of variables) and, for a failure,
the exception it raises.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace

from .types import BOOL, INT, NONE, STR, T, comparable
from .values import (FLOAT_ERROR, NON_ASCII_ERROR, dict_literal, seq_literal, set_literal,
                     str_literal)

MUTATION_ACCESS_ERROR = (
    "SyntaxError: in-line mutation and access of the same object is not supported by "
    "pytla; separate actions by declaring the mutated object into a different variable "
    "instead.")
LIST_COMP_ERROR = ("SyntaxError: list comprehensions are not supported by pytla; use a "
                   "C-style for-loop (for i in range(len(x))) instead.")
DICT_COMP_ERROR = ("SyntaxError: dictionary comprehensions are not supported by pytla; "
                   "build the dictionary with a C-style for-loop instead.")
TERNARY_ERROR = ("SyntaxError: conditional expressions are not supported by pytla; use "
                 "an if/else statement instead.")
LAMBDA_ERROR = ("SyntaxError: lambdas are only supported by pytla as key= arguments of "
                "sorted(), min(), max() and list.sort(); define a named function instead.")
BITWISE_ERROR = "TypeError: bitwise operators on integers are not supported by pytla."
GENERATOR_ERROR = "SyntaxError: generators and async functions are not supported by pytla."
FSTRING_ERROR = ("SyntaxError: f-strings are only supported by pytla with int, bool and "
                 "str values and no format specs.")
LIST_OF_SET_ERROR = ("TypeError: conversion from a set to a list is not supported by "
                     "pytla; use sorted() instead.")
FILE_ERROR = "PermissionError: file and resource access is not supported by pytla."
DIVISION_WARNING = ("float division is not supported by pytla; '/' will be treated as "
                    "integer division ('//') instead.")
LIST_TUPLE_WARNING = ("comparison between a list and a tuple is treated as a comparison "
                      "between two lists by pytla; [1] == (1,) will be True, unlike in Python.")
SET_REMOVE_WARNING = ("set.remove() is translated like discard(): removing an absent "
                      "element will not raise KeyError.")


@dataclass(frozen=True)
class V:
    text: str
    type: T


@dataclass(frozen=True)
class S:
    """One evaluation path."""
    conds: tuple[str, ...] = ()
    effects: tuple[tuple[str, str], ...] = ()     # python variable -> new value
    mutated: frozenset = frozenset()
    bindings: tuple[tuple[str, V], ...] = ()
    exc: str | None = None
    key: tuple = ()
    reads: frozenset = frozenset()

    def cond(self, text: str) -> "S | None":
        if text == "TRUE" or text in self.conds:
            return self
        if text == "FALSE" or neg(text) in self.conds:
            return None
        return replace(self, conds=self.conds + (text,))

    def effect(self, var: str, value: str) -> "S":
        eff = tuple((k, v) for k, v in self.effects if k != var) + ((var, value),)
        return replace(self, effects=eff)

    def get_effect(self, var: str) -> str | None:
        for k, v in self.effects:
            if k == var:
                return v
        return None

    def bind(self, name: str, value: V) -> "S":
        b = tuple((k, v) for k, v in self.bindings if k != name) + ((name, value),)
        return replace(self, bindings=b)

    def binding(self, name: str) -> V | None:
        for k, v in self.bindings:
            if k == name:
                return v
        return None

    def same_as(self, other: "S") -> bool:
        return (self.conds == other.conds and self.effects == other.effects
                and self.exc == other.exc and self.mutated == other.mutated
                and self.bindings == other.bindings)


Paths = list  # list[tuple[S, V | None]]

_ATOM = re.compile(r"[A-Za-z_][A-Za-z0-9_']*|\d+|\"(?:[^\"\\]|\\.)*\"|@")
_CLOSE = {"(": ")", "[": "]", "{": "}", "<<": ">>"}


def _skip_group(text: str, i: int) -> int:
    """Index just after the bracket group starting at text[i], or -1."""
    opener = "<<" if text.startswith("<<", i) else text[i]
    if opener not in _CLOSE:
        return -1
    stack = [_CLOSE[opener]]
    i += len(opener)
    while i < len(text) and stack:
        if text[i] == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if text.startswith("<<", i):
            stack.append(">>")
            i += 2
            continue
        if text.startswith(">>", i) and stack[-1] == ">>":
            stack.pop()
            i += 2
            continue
        ch = text[i]
        if ch in "([{":
            stack.append(_CLOSE[ch])
        elif ch in ")]}":
            if stack[-1] != ch:
                return -1
            stack.pop()
        i += 1
    return i if not stack else -1


def is_atomic(text: str) -> bool:
    text = text.strip()
    if not text:
        return True
    i = 0
    if text[0] in "([{" or text.startswith("<<"):
        i = _skip_group(text, 0)
        if i < 0:
            return False
    else:
        m = _ATOM.match(text)
        if not m:
            return False
        i = m.end()
    while i < len(text) and text[i] in "([":
        i = _skip_group(text, i)
        if i < 0:
            return False
    return i == len(text)


def p(text: str) -> str:
    return text if is_atomic(text) else f"({text})"


_INVERSE = {" = ": " # ", " # ": " = ", " < ": " >= ", " >= ": " < ", " > ": " <= ",
            " <= ": " > ", " \\in ": " \\notin ", " \\notin ": " \\in "}


def neg(text: str) -> str:
    if text == "TRUE":
        return "FALSE"
    if text == "FALSE":
        return "TRUE"
    if text.startswith("~") and is_atomic(text[1:]):
        return text[1:]
    for op, inverse in _INVERSE.items():
        if text.count(op) == 1:
            left, right = text.split(op)
            if is_atomic(left) and is_atomic(right):
                return left + inverse + right
    return f"~{p(text)}"


def conj(parts: list[str]) -> str:
    parts = [x for x in parts if x != "TRUE"]
    if "FALSE" in parts:
        return "FALSE"
    if not parts:
        return "TRUE"
    if len(parts) == 1:
        return parts[0]
    return " /\\ ".join(p(x) for x in parts)


def literal_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = literal_int(node.operand)
        return -inner if inner is not None else None
    return None


def int_text(n: int) -> str:
    return str(n)


class ExprTranslator:
    def __init__(self, ctx):
        self.ctx = ctx

    # ------------------------------------------------------------------ plumbing
    def error(self, message: str, node: ast.AST):
        self.ctx.error(message, node)

    def ev(self, node: ast.AST, s: S) -> Paths:
        method = getattr(self, "ev_" + type(node).__name__, None)
        if method is None:
            self.error(f"SyntaxError: {_describe(node)} is not supported by pytla.", node)
        return method(node, s)

    def seq(self, nodes: list[ast.AST], s: S) -> list[tuple[S, list[V] | None]]:
        results: list[tuple[S, list[V] | None]] = [(s, [])]
        for n in nodes:
            new = []
            for s1, vs in results:
                if s1.exc:
                    new.append((s1, None))
                    continue
                for s2, v in self.ev(n, s1):
                    new.append((s2, None if s2.exc else vs + [v]))
            results = new
        return results

    def lift(self, nodes, s, build) -> Paths:
        """Evaluate nodes left to right, then build(values, state) -> V or Paths."""
        out: Paths = []
        for s1, vs in self.seq(nodes, s):
            if s1.exc:
                out.append((s1, None))
                continue
            r = build(vs, s1)
            if isinstance(r, V):
                out.append((s1, r))
            else:
                out.extend(r)
        return out

    def pure(self, node: ast.AST, s: S | None = None, what: str = "") -> V:
        """Translate an expression that must have a single path and no effects."""
        s = s or S()
        paths = self.ev(node, s)
        if len(paths) != 1 or paths[0][0].exc or paths[0][0].effects != s.effects \
                or paths[0][0].conds != s.conds:
            self.error(f"SyntaxError: mutation inside {what or 'this expression'} is not "
                       f"supported by pytla; perform the mutation on its own line first.", node)
        return paths[0][1]

    def type_of(self, node) -> T:
        return self.ctx.types.of(node)

    def may_fail(self, s: S, exc: str, fail_cond: str) -> list[S]:
        """The success path (and, inside a matching try, the failure path) of an operation."""
        if not self.ctx.catches(exc):
            return [s]
        ok = s.cond(neg(fail_cond))
        bad = s.cond(fail_cond)
        out = []
        if ok is not None:
            out.append(ok)
        if bad is not None:
            out.append(replace(bad, exc=exc))
        return out

    # ------------------------------------------------------------------ truthiness
    def truthy(self, v: V) -> str:
        k = v.type.kind
        if k == "bool":
            return v.text
        if k in ("str", "list", "tuple", "dict"):
            return f"{p(v.text)} # << >>"
        if k == "set":
            return f"{p(v.text)} # {{}}"
        if k == "none":
            return "FALSE"
        return f"{p(v.text)} # 0"

    def cond(self, node: ast.AST, s: S) -> Paths:
        """Translate an expression used as a condition; values are TLA+ booleans."""
        if isinstance(node, ast.BoolOp):
            return self._boolop_cond(node, s)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return [(s1, None if s1.exc else V(neg(v.text), BOOL))
                    for s1, v in self.cond(node.operand, s)]
        return [(s1, None if s1.exc else V(self.truthy(v), BOOL)) for s1, v in self.ev(node, s)]

    def _boolop_cond(self, node: ast.BoolOp, s: S) -> Paths:
        is_and = isinstance(node.op, ast.And)
        results = self.cond(node.values[0], s)
        for index, operand in enumerate(node.values[1:], 1):
            new: Paths = []
            for s1, v1 in results:
                if s1.exc:
                    new.append((s1, None))
                    continue
                rb = self.cond(operand, s1)
                if len(rb) == 1 and rb[0][0].same_as(s1):
                    op = " /\\ " if is_and else " \\/ "
                    new.append((rb[0][0], V(p(v1.text) + op + p(rb[0][1].text), BOOL)))
                    continue
                split = (id(node), index)
                short = s1.cond(neg(v1.text) if is_and else v1.text)
                if short is not None:
                    new.append((replace(short, key=short.key + (split, 0)),
                                V("FALSE" if is_and else "TRUE", BOOL)))
                go_on = s1.cond(v1.text if is_and else neg(v1.text))
                if go_on is not None:
                    go_on = replace(go_on, key=go_on.key + (split, 1))
                    new.extend(self.cond(operand, go_on))
            results = new
        return results

    # ------------------------------------------------------------------ atoms
    def ev_Constant(self, node, s):
        v = node.value
        if isinstance(v, bool):
            return [(s, V("TRUE" if v else "FALSE", BOOL))]
        if isinstance(v, int):
            return [(s, V(int_text(v), INT))]
        if isinstance(v, float) or isinstance(v, complex):
            self.error(FLOAT_ERROR, node)
        if isinstance(v, str):
            for ch in v:
                if not (32 <= ord(ch) < 127) and ch not in "\n\t\r\f":
                    self.error(NON_ASCII_ERROR, node)
            self.ctx.lib.chars.update(v)
            return [(s, V(str_literal(v), STR))]
        if v is None:
            self.ctx.uses_none = True
            return [(s, V("PyNone", NONE))]
        self.error(f"SyntaxError: {type(v).__name__} literals are not supported by pytla.", node)

    def ev_Name(self, node, s):
        return [self.read_var(node.id, node, s)]

    def read_var(self, name: str, node: ast.AST, s: S) -> tuple[S, V]:
        bound = s.binding(name)
        if bound is not None:
            return s, bound
        ctx = self.ctx
        if name in ctx.subst:
            return s, V(p(ctx.subst[name]), ctx.var_type(name))
        kind = ctx.var_kind(name)
        if kind is None:
            self.error(f"NameError: name '{name}' is not defined", node)
        if kind in ("helper", "builtin"):
            self.error(f"SyntaxError: functions are only supported by pytla when called, "
                       f"e.g. {name}(...).", node)
        if name in s.mutated:
            self.error(MUTATION_ACCESS_ERROR, node)
        if kind == "shared":
            s = replace(s, reads=s.reads | {name})
        return s, V(ctx.var_text(name), ctx.var_type(name))

    def ev_NamedExpr(self, node, s):
        out = []
        for s1, v in self.ev(node.value, s):
            if s1.exc:
                out.append((s1, None))
                continue
            name = node.target.id
            self.ctx.check_assignable(name, node)
            s1 = s1.effect(name, v.text).bind(name, v)
            out.append((s1, v))
        return out

    # ------------------------------------------------------------------ collections
    def ev_List(self, node, s):
        t = self.type_of(node)
        return self.lift(node.elts, s, lambda vs, s1: V(seq_literal([v.text for v in vs]), t))

    def ev_Tuple(self, node, s):
        t = self.type_of(node)
        return self.lift(node.elts, s, lambda vs, s1: V(seq_literal([v.text for v in vs]), t))

    def ev_Set(self, node, s):
        t = self.type_of(node)
        return self.lift(node.elts, s, lambda vs, s1: V(set_literal([v.text for v in vs]), t))

    def ev_Dict(self, node, s):
        if any(k is None for k in node.keys):
            self.error("SyntaxError: '**' unpacking in dictionaries is not supported by pytla.", node)
        t = self.type_of(node)
        nodes = []
        for k, v in zip(node.keys, node.values):
            nodes += [k, v]

        def build(vs, s1):
            pairs: dict[str, str] = {}
            for i in range(0, len(vs), 2):
                pairs.pop(vs[i].text, None)
                pairs[vs[i].text] = vs[i + 1].text
            return V(dict_literal(list(pairs.items()), self.ctx.fresh("k")), t)
        return self.lift(nodes, s, build)

    def ev_JoinedStr(self, node, s):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(value)
            elif isinstance(value, ast.FormattedValue):
                if value.format_spec is not None or value.conversion not in (-1, 115):
                    self.error(FSTRING_ERROR, node)
                parts.append(value.value)
            else:
                self.error(FSTRING_ERROR, node)

        def build(vs, s1):
            texts = []
            for v in vs:
                texts.append(self.to_str(v, node))
            texts = [t for t in texts if t != "<< >>"]
            if not texts:
                return V("<< >>", STR)
            return V(" \\o ".join(p(t) for t in texts), STR)
        return self.lift(parts, s, build)

    def to_str(self, v: V, node) -> str:
        k = v.type.kind
        if k == "str":
            return v.text
        if k == "int":
            return f"{self.ctx.lib.use('PyStr')}({v.text})"
        if k == "bool":
            return f"{self.ctx.lib.use('PyBoolStr')}({v.text})"
        if k == "none":
            return str_literal("None")
        self.error(FSTRING_ERROR, node)

    # ------------------------------------------------------------------ unsupported
    def ev_ListComp(self, node, s):
        self.error(LIST_COMP_ERROR, node)

    def ev_DictComp(self, node, s):
        self.error(DICT_COMP_ERROR, node)

    def ev_SetComp(self, node, s):
        self.error("SyntaxError: set comprehensions are not supported by pytla; use a "
                   "C-style for-loop (for i in range(len(x))) instead.", node)

    def ev_GeneratorExp(self, node, s):
        self.error("SyntaxError: generator expressions are not supported by pytla; use a "
                   "C-style for-loop (for i in range(len(x))) instead.", node)

    def ev_IfExp(self, node, s):
        self.error(TERNARY_ERROR, node)

    def ev_Lambda(self, node, s):
        self.error(LAMBDA_ERROR, node)

    def ev_Await(self, node, s):
        self.error(GENERATOR_ERROR, node)

    ev_Yield = ev_YieldFrom = ev_Await

    def ev_Starred(self, node, s):
        self.error("SyntaxError: '*' unpacking is not supported by pytla.", node)

    def ev_Attribute(self, node, s):
        self.error(f"AttributeError: attribute access ('.{node.attr}') is only supported by "
                   f"pytla for method calls.", node)

    # ------------------------------------------------------------------ operators
    def ev_UnaryOp(self, node, s):
        if isinstance(node.op, ast.Not):
            return self.cond(node, s)
        if isinstance(node.op, ast.Invert):
            self.error(BITWISE_ERROR, node)
        lit = literal_int(node)
        if lit is not None:
            return [(s, V(int_text(lit), INT))]

        def build(vs, s1):
            v = vs[0]
            if isinstance(node.op, ast.UAdd):
                return v
            return V(f"-{p(v.text)}", INT)
        return self.lift([node.operand], s, build)

    def ev_BoolOp(self, node, s):
        types = [self.type_of(v) for v in node.values]
        if all(t.kind == "bool" for t in types):
            return self._boolop_cond(node, s)
        is_and = isinstance(node.op, ast.And)
        t = self.type_of(node)
        results = self.ev(node.values[0], s)
        for index, operand in enumerate(node.values[1:], 1):
            new: Paths = []
            for s1, v1 in results:
                if s1.exc:
                    new.append((s1, None))
                    continue
                rb = self.ev(operand, s1)
                test = self.truthy(v1)
                if len(rb) == 1 and rb[0][0].same_as(s1):
                    vb = rb[0][1]
                    text = (f"IF {test} THEN {vb.text} ELSE {v1.text}" if is_and
                            else f"IF {test} THEN {v1.text} ELSE {vb.text}")
                    new.append((rb[0][0], V(text, t)))
                    continue
                split = (id(node), index)
                short = s1.cond(neg(test) if is_and else test)
                if short is not None:
                    new.append((replace(short, key=short.key + (split, 0)), v1))
                go_on = s1.cond(test if is_and else neg(test))
                if go_on is not None:
                    new.extend(self.ev(operand, replace(go_on, key=go_on.key + (split, 1))))
            results = new
        return results

    def ev_BinOp(self, node, s):
        op = node.op
        lt, rt = self.type_of(node.left), self.type_of(node.right)
        if isinstance(op, (ast.LShift, ast.RShift, ast.Invert)):
            self.error(BITWISE_ERROR, node)
        if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            if lt.kind != "set" and rt.kind != "set":
                self.error(BITWISE_ERROR, node)
        if isinstance(op, ast.MatMult):
            self.error("SyntaxError: the '@' operator is not supported by pytla.", node)
        if isinstance(op, ast.Div):
            self.ctx.warn(DIVISION_WARNING)
        t = self.type_of(node)

        def build(vs, s1):
            a, b = vs
            A, B = p(a.text), p(b.text)
            if isinstance(op, ast.Add):
                if lt.is_seq or rt.is_seq:
                    if lt.kind == "str" and rt.kind not in ("str", "unknown") \
                            or rt.kind == "str" and lt.kind not in ("str", "unknown"):
                        self.error(f'TypeError: can only concatenate str (not "{rt if lt.kind == "str" else lt}") to str', node)
                    return V(f"{A} \\o {B}", t)
                return V(f"{A} + {B}", t)
            if isinstance(op, ast.Sub):
                if lt.kind == "set":
                    return V(f"{A} \\ {B}", t)
                return V(f"{A} - {B}", t)
            if isinstance(op, ast.Mult):
                if lt.is_seq:
                    return V(f"{self.ctx.lib.use('PyRepeat')}({a.text}, {b.text})", t)
                if rt.is_seq:
                    return V(f"{self.ctx.lib.use('PyRepeat')}({b.text}, {a.text})", t)
                return V(f"{A} * {B}", t)
            if isinstance(op, (ast.FloorDiv, ast.Div, ast.Mod)):
                paths = self.may_fail(s1, "ZeroDivisionError", f"{B} = 0")
                if isinstance(op, ast.Mod):
                    divisor = literal_int(node.right)
                    if divisor is not None and divisor > 0:
                        text = f"{A} % {B}"
                    else:
                        text = f"{self.ctx.lib.use('PyMod')}({a.text}, {b.text})"
                else:
                    text = f"{A} \\div {B}"
                return [(x, None if x.exc else V(text, INT)) for x in paths]
            if isinstance(op, ast.Pow):
                return V(f"{A}^{B}", INT)
            if isinstance(op, ast.BitAnd):
                return V(f"{A} \\cap {B}", t)
            if isinstance(op, ast.BitOr):
                return V(f"{A} \\cup {B}", t)
            if isinstance(op, ast.BitXor):
                return V(f"({A} \\ {B}) \\cup ({B} \\ {A})", t)
            self.error(f"SyntaxError: {_describe(node)} is not supported by pytla.", node)
        return self.lift([node.left, node.right], s, build)

    def ev_Compare(self, node, s):
        operands = [node.left] + list(node.comparators)
        if len(operands) > 2:
            for extra in operands[2:]:
                probe = self.ev(extra, S())
                if len(probe) != 1 or probe[0][0].effects:
                    self.error("SyntaxError: mutation inside a chained comparison is not "
                               "supported by pytla; perform the mutation on its own line first.", extra)

        def build(vs, s1):
            parts = []
            for i, op in enumerate(node.ops):
                parts.append(self.compare(op, vs[i], vs[i + 1], operands[i], operands[i + 1], node))
            return V(conj(parts) if len(parts) > 1 else parts[0], BOOL)
        return self.lift(operands, s, build)

    def compare(self, op, a: V, b: V, an, bn, node) -> str:
        A, B = p(a.text), p(b.text)
        if isinstance(op, (ast.In, ast.NotIn)):
            text = self.membership(a, b, node)
            return text if isinstance(op, ast.In) else neg(text)
        ta, tb = a.type, b.type
        if isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
            if ta.kind == "none" or tb.kind == "none":
                self.ctx.uses_none = True
            elif not comparable(ta, tb):
                self.error(f"TypeError: comparison between {ta} and {tb} is not supported by pytla.", node)
            elif {ta.kind, tb.kind} == {"list", "tuple"}:
                self.ctx.warn(LIST_TUPLE_WARNING)
            return f"{A} = {B}" if isinstance(op, (ast.Is, ast.Eq)) else f"{A} # {B}"
        if not comparable(ta, tb) or ta.kind == "none" or tb.kind == "none":
            self.error(f"TypeError: comparison between {ta} and {tb} is not supported by pytla.", node)
        if {ta.kind, tb.kind} == {"list", "tuple"}:
            self.ctx.warn(LIST_TUPLE_WARNING)
        t = ta if ta.known else tb
        if t.kind in ("int", "unknown"):
            sym = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}[type(op)]
            return f"{A} {sym} {B}"
        if t.kind == "set":
            sym = {ast.Lt: "\\subset", ast.LtE: "\\subseteq", ast.Gt: "\\supset",
                   ast.GtE: "\\supseteq"}[type(op)]
            return f"{A} {sym} {B}"
        if t.kind == "dict":
            self.error("TypeError: '<' is not supported between instances of 'dict' and 'dict'", node)
        less = self.ctx.lib.less
        if isinstance(op, ast.Lt):
            return less(t, a.text, b.text)
        if isinstance(op, ast.Gt):
            return less(t, b.text, a.text)
        if isinstance(op, ast.LtE):
            return neg(less(t, b.text, a.text))
        return neg(less(t, a.text, b.text))

    def membership(self, a: V, b: V, node) -> str:
        k = b.type.kind
        if k == "str":
            return f"{self.ctx.lib.use('PyContains')}({b.text}, {a.text})"
        if k in ("list", "tuple"):
            if not comparable(a.type, b.type.element()):
                self.error(f"TypeError: comparison between {a.type} and {b.type.element()} is not supported by pytla.", node)
            return f"{p(a.text)} \\in {self.ctx.lib.use('PyElems')}({b.text})"
        if k == "set":
            return f"{p(a.text)} \\in {p(b.text)}"
        if k == "dict":
            return f"{p(a.text)} \\in DOMAIN {p(b.text)}"
        return f"{p(a.text)} \\in {p(b.text)}"

    # ------------------------------------------------------------------ subscripts
    def index_text(self, base: str, index: V, index_node) -> str:
        """1-based TLA+ index of Python index `index` into sequence `base`."""
        lit = literal_int(index_node) if index_node is not None else None
        if lit is not None:
            if lit >= 0:
                return int_text(lit + 1)
            if lit == -1:
                return f"Len({base})"
            return f"Len({base}) - {-lit - 1}"
        i = p(index.text)
        return f"IF {i} < 0 THEN Len({base}) + {i} + 1 ELSE {i} + 1"

    def ev_Subscript(self, node, s):
        base_t = self.type_of(node.value)
        if isinstance(node.slice, ast.Slice):
            return self._slice(node, s, base_t)
        t = self.type_of(node)

        def build(vs, s1):
            b, i = vs
            if base_t.kind == "dict":
                paths = self.may_fail(s1, "KeyError", f"{p(i.text)} \\notin DOMAIN {p(b.text)}")
                return [(x, None if x.exc else V(f"{p(b.text)}[{i.text}]", t)) for x in paths]
            if base_t.kind == "set":
                self.error("TypeError: 'set' object is not subscriptable", node)
            idx = self.index_text(b.text, i, node.slice)
            paths = self.may_fail(s1, "IndexError", self.out_of_range(b.text, i, node.slice))
            text = f"{p(b.text)}[{idx}]"
            if base_t.kind == "str":
                text = f"<<{text}>>"
            return [(x, None if x.exc else V(text, t)) for x in paths]
        return self.lift([node.value, node.slice], s, build)

    def out_of_range(self, base: str, index: V, index_node) -> str:
        lit = literal_int(index_node) if index_node is not None else None
        if lit is not None:
            return f"Len({base}) < {lit + 1}" if lit >= 0 else f"Len({base}) < {-lit}"
        i = p(index.text)
        return f"{i} >= Len({base}) \\/ {i} < -Len({base})"

    def _slice(self, node, s, base_t):
        sl = node.slice
        if base_t.kind not in ("list", "tuple", "str", "unknown"):
            self.error(f"TypeError: '{base_t}' object is not subscriptable", node)
        step_lit = literal_int(sl.step) if sl.step is not None else 1
        if step_lit == 0:
            self.error("ValueError: slice step cannot be zero", node)
        parts = [node.value] + [x for x in (sl.lower, sl.upper, sl.step) if x is not None]

        def build(vs, s1):
            it = iter(vs[1:])
            lower = next(it).text if sl.lower is not None else None
            upper = next(it).text if sl.upper is not None else None
            step = next(it).text if sl.step is not None else "1"
            b = vs[0].text
            if lower is None and upper is None and step == "1":
                return V(b, base_t)
            if step == "1" and lower is not None and upper is None and literal_int(sl.lower) is not None \
                    and literal_int(sl.lower) >= 0:
                n = literal_int(sl.lower)
                if n == 0:
                    return V(b, base_t)
                if n == 1:
                    return V(f"IF {b} = << >> THEN << >> ELSE Tail({b})", base_t)
            self.ctx.lib.use("PySlice")
            text = (f"PySlice({b}, {'TRUE' if lower is not None else 'FALSE'}, {lower or 0}, "
                    f"{'TRUE' if upper is not None else 'FALSE'}, {upper or 0}, {step})")
            return V(text, base_t)
        return self.lift(parts, s, build)

    # ------------------------------------------------------------------ calls
    def ev_Call(self, node, s):
        from .calls import translate_call
        return translate_call(self, node, s)


def _describe(node: ast.AST) -> str:
    names = {
        "BinOp": "this operator", "Starred": "'*' unpacking", "Slice": "a slice here",
        "Attribute": "attribute access", "Global": "'global'", "With": "'with'",
    }
    return names.get(type(node).__name__, f"'{type(node).__name__}' syntax")
