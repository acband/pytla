"""Calls: built-in functions, methods, calls to other tagged functions, and stores."""
from __future__ import annotations

import ast
from dataclasses import replace

from .analysis import TypeEnv
from .expressions import (FILE_ERROR, LAMBDA_ERROR, LIST_OF_SET_ERROR, SET_REMOVE_WARNING,
                          ExprTranslator, S, V, literal_int, neg, p)
from .types import BOOL, INT, NONE, STR, UNKNOWN, T, list_of, set_of, tuple_of
from .values import python_to_tla

ITER_ERROR = ("TypeError: {name}() is not supported by pytla; use a C-style for-loop "
              "(for i in range(len(x))) instead.")
KEY_ERROR = ("SyntaxError: key= is only supported by pytla with a lambda, e.g. "
             "key=lambda x: len(x).")
_SIMPLE_TYPES = {"int": {"int", "bool"}, "bool": {"bool"}, "str": {"str"}, "list": {"list"},
                 "tuple": {"tuple"}, "set": {"set"}, "dict": {"dict"}, "object": None}


def is_lvalue(tr: ExprTranslator, node: ast.AST) -> bool:
    while isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Slice):
            return False
        node = node.value
    return isinstance(node, ast.Name) and tr.ctx.var_kind(node.id) in ("local", "param", "shared")


def update_lvalue(tr: ExprTranslator, node: ast.AST, fn, s: S, compose: bool = False) -> list[S]:
    """Store into `node`; fn(old_text, state) -> [(state, new_text)].

    Returns the resulting paths (failure paths carry `exc`).
    """
    ctx = tr.ctx
    if isinstance(node, ast.Name):
        name = node.id
        ctx.check_assignable(name, node)
        current = s.get_effect(name) if compose else None
        if current is None:
            if name in s.mutated and not compose:
                tr.error(_mutation_access(), node)
            current = ctx.var_text(name)
        out = []
        for s1, new in fn(current, s):
            if s1.exc:
                out.append(s1)
                continue
            out.append(replace(s1.effect(name, new), mutated=s1.mutated | {name}))
        return out
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Slice):
            tr.error("SyntaxError: slice assignment is not supported by pytla.", node)
        base_t = tr.type_of(node.value)
        if base_t.kind == "str":
            tr.error("TypeError: 'str' object does not support item assignment", node)
        if base_t.kind == "tuple":
            tr.error("TypeError: 'tuple' object does not support item assignment", node)
        if base_t.kind == "set":
            tr.error("TypeError: 'set' object does not support item assignment", node)
        out: list[S] = []
        for s1, iv in tr.ev(node.slice, s):
            if s1.exc:
                out.append(s1)
                continue

            def inner(old, s2, iv=iv):
                res = []
                if base_t.kind == "dict":
                    ctx.lib.use("Put")
                    for s3, new in fn(f"{p(old)}[{iv.text}]", s2):
                        res.append((s3, None if s3.exc else f"Put({old}, {iv.text}, {new})"))
                    return res
                idx = tr.index_text(old, iv, node.slice)
                fail = tr.out_of_range(old, iv, node.slice)
                for st in tr.may_fail(s2, "IndexError", fail):
                    if st.exc:
                        res.append((st, None))
                        continue
                    if not ctx.catches("IndexError"):
                        st = st.cond(f'Assert({neg(fail)}, "IndexError: list assignment index out of range")')
                    for s3, new in fn(f"{p(old)}[{idx}]", st):
                        res.append((s3, None if s3.exc else f"[{old} EXCEPT ![{idx}] = {new}]"))
                return res
            out.extend(update_lvalue(tr, node.value, inner, s1, compose))
        return out
    if isinstance(node, ast.Attribute):
        tr.error("AttributeError: attribute assignment is not supported by pytla.", node)
    tr.error("SyntaxError: this assignment target is not supported by pytla.", node)


def _mutation_access():
    from .expressions import MUTATION_ACCESS_ERROR
    return MUTATION_ACCESS_ERROR


def mutate(tr, recv_node, s, make_new, value=None):
    """Apply an in-place change to the object recv_node names (if it is a variable).

    make_new(old_text) -> new text.  Returns paths with `value` (or PyNone).
    """
    result = value or V("PyNone", NONE)
    if result.text == "PyNone":
        tr.ctx.uses_none = True
    if not is_lvalue(tr, recv_node):
        return [(s, result)]
    states = update_lvalue(tr, recv_node, lambda old, st: [(st, make_new(old))], s)
    return [(x, None if x.exc else result) for x in states]


def _no_keywords(tr, node, allowed=()):
    for kw in node.keywords:
        if kw.arg not in allowed:
            name = kw.arg or "**"
            tr.error(f"TypeError: keyword argument '{name}' is not supported by pytla here.", node)


def _keyword(node, name):
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _first_char(text: str) -> str:
    if text.startswith("<<") and text.endswith(">>"):
        inner = text[2:-2]
        if inner.count(",") == 0 or inner.startswith('"') and inner.count('"') == 2:
            return inner
    return f"{p(text)}[1]"


class KeyFn:
    """A key= lambda, applied to element texts."""

    def __init__(self, tr, lam: ast.Lambda, elem_t: T):
        if not isinstance(lam, ast.Lambda):
            tr.error(KEY_ERROR, lam)
        args = lam.args
        if len(args.args) != 1 or args.vararg or args.kwarg or args.kwonlyargs:
            tr.error("SyntaxError: a key= lambda must take exactly one argument.", lam)
        self.tr = tr
        self.lam = lam
        self.param = args.args[0].arg
        env = TypeEnv(dict(tr.ctx.types.names), tr.ctx.types.helper_results)
        env.names[self.param] = elem_t
        self.type = env.of(lam.body)
        self.elem_t = elem_t

    def __call__(self, text: str) -> str:
        saved = self.tr.ctx.types.names.get(self.param)
        self.tr.ctx.types.names[self.param] = self.elem_t
        try:
            v = self.tr.pure(self.lam.body, S().bind(self.param, V(text, self.elem_t)), "a key= lambda")
        finally:
            if saved is None:
                self.tr.ctx.types.names.pop(self.param, None)
            else:
                self.tr.ctx.types.names[self.param] = saved
        return v.text


def as_sequence(tr, v: V, node) -> tuple[str, T]:
    """A TLA+ sequence holding the elements of v (sets become sequences)."""
    lib = tr.ctx.lib
    k = v.type.kind
    if k == "str":
        return f"{lib.use('PyChars')}({v.text})", STR
    if k == "set":
        return f"{lib.use('PySetToSeq')}({v.text})", v.type.elem or UNKNOWN
    if k == "dict":
        return f"{lib.use('PySetToSeq')}(DOMAIN {p(v.text)})", v.type.key or UNKNOWN
    return v.text, v.type.element()


def as_set(tr, v: V) -> str:
    lib = tr.ctx.lib
    k = v.type.kind
    if k == "set":
        return v.text
    if k == "str":
        return f"{lib.use('PyElems')}({lib.use('PyChars')}({v.text}))"
    if k == "dict":
        return f"DOMAIN {p(v.text)}"
    return f"{lib.use('PyElems')}({v.text})"


def sort_text(tr, seq: str, elem_t: T, key: KeyFn | None, reverse: bool) -> str:
    ctx = tr.ctx
    a, b = ctx.fresh("a"), ctx.fresh("b")
    ka, kb = (key(a), key(b)) if key else (a, b)
    kt = key.type if key else elem_t
    less = ctx.lib.less(kt, kb, ka) if reverse else ctx.lib.less(kt, ka, kb)
    return f"SortSeq({seq}, LAMBDA {a}, {b} : {less})"


def extreme_text(tr, seq: str, elem_t: T, key: KeyFn | None, is_max: bool) -> str:
    ctx = tr.ctx
    kt = key.type if key else elem_t
    if key is None and kt.kind in ("int", "unknown"):
        return f"{ctx.lib.use('PyMax' if is_max else 'PyMin')}({ctx.lib.use('PyElems')}({seq}))"
    s, i, j = ctx.fresh("s"), ctx.fresh("i"), ctx.fresh("j")
    K = (lambda x: key(x)) if key else (lambda x: x)

    def lt(x, y):
        return ctx.lib.less(kt, K(x), K(y))
    si, sj = f"{s}[{i}]", f"{s}[{j}]"
    if is_max:
        body = f"({j} < {i} => {lt(sj, si)}) /\\ ({j} > {i} => {neg(lt(si, sj))})"
    else:
        body = f"({j} < {i} => {lt(si, sj)}) /\\ ({j} > {i} => {neg(lt(sj, si))})"
    return (f"LET {s} == {seq} IN {s}[CHOOSE {i} \\in DOMAIN {s} : "
            f"\\A {j} \\in DOMAIN {s} : {body}]")


# ---------------------------------------------------------------------------- builtins

def translate_call(tr: ExprTranslator, node: ast.Call, s: S):
    f = node.func
    ctx = tr.ctx
    if any(isinstance(a, ast.Starred) for a in node.args):
        tr.error("SyntaxError: '*' unpacking is not supported by pytla.", node)
    if isinstance(f, ast.Lambda):
        tr.error(LAMBDA_ERROR, f)
    if isinstance(f, ast.Attribute):
        return _method(tr, node, s)
    if not isinstance(f, ast.Name):
        tr.error("SyntaxError: this kind of call is not supported by pytla.", node)
    name = f.id
    kind = ctx.var_kind(name)
    if kind == "helper":
        return _helper_call(tr, node, s)
    if kind in ("local", "param", "shared", "const"):
        tr.error(f"TypeError: calling '{name}' is not supported by pytla.", node)
    handler = BUILTINS.get(name)
    if handler is None:
        if name in ("enumerate", "zip"):
            tr.error(ITER_ERROR.format(name=name), node)
        if name in ("open", "input", "exec", "eval", "compile", "__import__"):
            tr.error(FILE_ERROR, node)
        if name == "range":
            tr.error("SyntaxError: range() is only supported by pytla as the iterable of a "
                     "for-loop.", node)
        if ctx.is_untagged_function(name):
            tr.error(f"TypeError: {name}() must be tagged with @tla to be called from a "
                     f"pytla function.", node)
        if kind is None and not ctx.is_builtin(name):
            tr.error(f"NameError: name '{name}' is not defined", node)
        tr.error(f"TypeError: {name}() is not supported by pytla.", node)
    return handler(tr, node, s)


def _arity(tr, node, lo, hi=None):
    hi = lo if hi is None else hi
    n = len(node.args)
    if not lo <= n <= hi:
        tr.error(f"TypeError: {node.func.id}() takes {lo if lo == hi else f'{lo} to {hi}'} "
                 f"argument(s) ({n} given)", node)


def _len(tr, node, s):
    _arity(tr, node, 1)
    _no_keywords(tr, node)

    def build(vs, s1):
        v = vs[0]
        if v.type.kind == "set":
            return V(f"Cardinality({v.text})", INT)
        if v.type.kind == "dict":
            return V(f"Cardinality(DOMAIN {p(v.text)})", INT)
        if v.type.kind in ("int", "bool", "none"):
            tr.error(f"TypeError: object of type '{v.type}' has no len()", node)
        return V(f"Len({v.text})", INT)
    return tr.lift(node.args, s, build)


def _abs(tr, node, s):
    _arity(tr, node, 1)
    return tr.lift(node.args, s, lambda vs, s1: V(f"{tr.ctx.lib.use('PyAbs')}({vs[0].text})", INT))


def _minmax(is_max):
    def handler(tr, node, s):
        _no_keywords(tr, node, ("key",))
        if not node.args:
            tr.error(f"TypeError: {node.func.id} expected at least 1 argument, got 0", node)
        key_node = _keyword(node, "key")

        def build(vs, s1):
            if len(vs) == 1:
                seq, elem_t = as_sequence(tr, vs[0], node)
                if vs[0].type.kind == "set" and key_node is None and elem_t.kind in ("int", "unknown"):
                    return V(f"{tr.ctx.lib.use('PyMax' if is_max else 'PyMin')}({vs[0].text})", elem_t)
            else:
                seq = "<<" + ", ".join(v.text for v in vs) + ">>"
                elem_t = vs[0].type
            key = KeyFn(tr, key_node, elem_t) if key_node is not None else None
            return V(extreme_text(tr, seq, elem_t, key, is_max), elem_t)
        return tr.lift(node.args, s, build)
    return handler


def _sum(tr, node, s):
    _arity(tr, node, 1, 2)
    _no_keywords(tr, node)

    def build(vs, s1):
        v = vs[0]
        lib = tr.ctx.lib
        if v.type.kind == "set":
            text = f"{lib.use('PySetSum')}({v.text})"
        else:
            seq, _ = as_sequence(tr, v, node)
            text = f"{lib.use('PySum')}({seq})"
        if len(vs) == 2:
            text = f"{p(vs[1].text)} + {text}"
        return V(text, INT)
    return tr.lift(node.args, s, build)


def _sorted(tr, node, s):
    _arity(tr, node, 1)
    _no_keywords(tr, node, ("key", "reverse"))
    key_node = _keyword(node, "key")
    reverse = _reverse_flag(tr, node)

    def build(vs, s1):
        seq, elem_t = as_sequence(tr, vs[0], node)
        key = KeyFn(tr, key_node, elem_t) if key_node is not None else None
        return V(sort_text(tr, seq, elem_t, key, reverse), list_of(elem_t))
    return tr.lift(node.args, s, build)


def _reverse_flag(tr, node) -> bool:
    rev = _keyword(node, "reverse")
    if rev is None:
        return False
    if isinstance(rev, ast.Constant) and isinstance(rev.value, bool):
        return rev.value
    tr.error("SyntaxError: reverse= must be True or False for pytla.", rev)


def _reversed(tr, node, s):
    _arity(tr, node, 1)

    def build(vs, s1):
        seq, elem_t = as_sequence(tr, vs[0], node)
        return V(f"{tr.ctx.lib.use('PyReversed')}({seq})", list_of(elem_t))
    return tr.lift(node.args, s, build)


def _anyall(is_any):
    def handler(tr, node, s):
        _arity(tr, node, 1)

        def build(vs, s1):
            v = vs[0]
            x = tr.ctx.fresh("x")
            q = "\\E" if is_any else "\\A"
            if v.type.kind == "set":
                elem = V(x, v.type.elem or UNKNOWN)
                return V(f"{q} {x} \\in {v.text} : {tr.truthy(elem)}", BOOL)
            seq, elem_t = as_sequence(tr, v, node)
            elem = V(f"{p(seq)}[{x}]", elem_t)
            return V(f"{q} {x} \\in DOMAIN {p(seq)} : {tr.truthy(elem)}", BOOL)
        return tr.lift(node.args, s, build)
    return handler


def _list(kind):
    def handler(tr, node, s):
        _arity(tr, node, 0, 1)
        if not node.args:
            return [(s, V("<< >>", T(kind, UNKNOWN)))]

        def build(vs, s1):
            v = vs[0]
            k = v.type.kind
            if k == "set":
                tr.error(LIST_OF_SET_ERROR.replace("a list", f"a {kind}"), node)
            if k == "dict":
                tr.error(f"TypeError: conversion from a dict to a {kind} is not supported by "
                         f"pytla; use sorted() instead.", node)
            if k == "str":
                return V(f"{tr.ctx.lib.use('PyChars')}({v.text})", T(kind, STR))
            return V(v.text, T(kind, v.type.element()))
        return tr.lift(node.args, s, build)
    return handler


def _set(tr, node, s):
    _arity(tr, node, 0, 1)
    if not node.args:
        return [(s, V("{}", set_of(UNKNOWN)))]
    return tr.lift(node.args, s, lambda vs, s1: V(as_set(tr, vs[0]), set_of(vs[0].type.element())))


def _dict(tr, node, s):
    _arity(tr, node, 0, 1)
    _no_keywords(tr, node)
    if not node.args:
        return [(s, V("<< >>", tr.type_of(node)))]

    def build(vs, s1):
        v = vs[0]
        if v.type.kind == "dict":
            return V(v.text, v.type)
        seq, _ = as_sequence(tr, v, node)
        return V(f"{tr.ctx.lib.use('PyDict')}({seq})", tr.type_of(node))
    return tr.lift(node.args, s, build)


def _int(tr, node, s):
    _arity(tr, node, 0, 1)
    _no_keywords(tr, node)
    if not node.args:
        return [(s, V("0", INT))]

    def build(vs, s1):
        v = vs[0]
        if v.type.kind == "str":
            lib = tr.ctx.lib
            paths = tr.may_fail(s1, "ValueError", neg(f"{lib.use('PyIsInt')}({v.text})"))
            return [(x, None if x.exc else V(f"{lib.use('PyInt')}({v.text})", INT)) for x in paths]
        if v.type.kind == "bool":
            return V(f"IF {v.text} THEN 1 ELSE 0", INT)
        return V(v.text, INT)
    return tr.lift(node.args, s, build)


def _str(tr, node, s):
    _arity(tr, node, 0, 1)
    if not node.args:
        return [(s, V("<< >>", STR))]

    def build(vs, s1):
        v = vs[0]
        if v.type.kind not in ("int", "bool", "str", "none"):
            tr.error("TypeError: str() is only supported by pytla for int, bool and str values.", node)
        return V(tr.to_str(v, node), STR)
    return tr.lift(node.args, s, build)


def _bool(tr, node, s):
    _arity(tr, node, 0, 1)
    if not node.args:
        return [(s, V("FALSE", BOOL))]
    return tr.lift(node.args, s, lambda vs, s1: V(tr.truthy(vs[0]), BOOL))


def _ord(tr, node, s):
    _arity(tr, node, 1)
    return tr.lift(node.args, s, lambda vs, s1: V(f"{tr.ctx.lib.use('PyOrd')}[{_first_char(vs[0].text)}]", INT))


def _chr(tr, node, s):
    _arity(tr, node, 1)
    return tr.lift(node.args, s, lambda vs, s1: V(f"<<{tr.ctx.lib.use('PyChr')}[{vs[0].text}]>>", STR))


def _isinstance(tr, node, s):
    _arity(tr, node, 2)
    t = tr.type_of(node.args[0])
    names = node.args[1].elts if isinstance(node.args[1], ast.Tuple) else [node.args[1]]
    accepted = set()
    for n in names:
        if not isinstance(n, ast.Name) or n.id not in _SIMPLE_TYPES:
            tr.error("TypeError: isinstance() is only supported by pytla with built-in types "
                     "(int, bool, str, list, tuple, set, dict).", node)
        kinds = _SIMPLE_TYPES[n.id]
        if kinds is None:
            return [(s, V("TRUE", BOOL))]
        accepted |= kinds
    if not t.known and t.kind != "none":
        tr.error("TypeError: the type of this value cannot be decided at translation time, so "
                 "isinstance() is not supported by pytla here.", node)
    return [(s, V("TRUE" if t.kind in accepted else "FALSE", BOOL))]


def _print(tr, node, s):
    tr.ctx.uses_none = True
    nodes = list(node.args) + [kw.value for kw in node.keywords]
    return tr.lift(nodes, s, lambda vs, s1: V("PyNone", NONE))


BUILTINS = {
    "len": _len, "abs": _abs, "min": _minmax(False), "max": _minmax(True), "sum": _sum,
    "sorted": _sorted, "reversed": _reversed, "any": _anyall(True), "all": _anyall(False),
    "list": _list("list"), "tuple": _list("tuple"), "set": _set, "dict": _dict,
    "int": _int, "str": _str, "bool": _bool, "ord": _ord, "chr": _chr,
    "isinstance": _isinstance, "print": _print,
}


# ---------------------------------------------------------------------------- methods

def _method(tr: ExprTranslator, node: ast.Call, s: S):
    f = node.func
    recv = f.value
    m = f.attr
    rt = tr.type_of(recv)
    kind = rt.kind
    handlers = {"list": LIST_METHODS, "tuple": TUPLE_METHODS, "set": SET_METHODS,
                "dict": DICT_METHODS, "str": STR_METHODS}.get(kind)
    if handlers is None:
        if isinstance(recv, ast.Name) and tr.ctx.var_kind(recv.id) is None:
            tr.error(f"NameError: name '{recv.id}' is not defined", recv)
        tr.error(f"AttributeError: the type of the object before '.{m}()' cannot be inferred "
                 f"by pytla.", node)
    if kind == "list" and m in ("insert", "remove"):
        tr.error(f"AttributeError: list.{m}() is not supported by pytla.", node)
    handler = handlers.get(m)
    if handler is None:
        tr.error(f"AttributeError: {kind}.{m}() is not supported by pytla.", node)
    allowed = ("key", "reverse") if m == "sort" else ()
    _no_keywords(tr, node, allowed)
    out = []
    for s1, rv in tr.ev(recv, s):
        if s1.exc:
            out.append((s1, None))
            continue
        out.extend(handler(tr, node, s1, rv))
    return out


def _with_args(tr, node, s, build):
    return tr.lift(node.args, s, build)


def _nargs(tr, node, lo, hi=None):
    hi = lo if hi is None else hi
    if not lo <= len(node.args) <= hi:
        tr.error(f"TypeError: {node.func.attr}() takes {lo if lo == hi else f'{lo} to {hi}'} "
                 f"argument(s) ({len(node.args)} given)", node)


def _l_append(tr, node, s, rv):
    _nargs(tr, node, 1)
    return _with_args(tr, node, s, lambda vs, s1: mutate(tr, node.func.value, s1,
                                                         lambda old: f"Append({old}, {vs[0].text})"))


def _l_extend(tr, node, s, rv):
    _nargs(tr, node, 1)

    def build(vs, s1):
        seq, _ = as_sequence(tr, vs[0], node)
        return mutate(tr, node.func.value, s1, lambda old: f"{p(old)} \\o {p(seq)}")
    return _with_args(tr, node, s, build)


def _l_pop(tr, node, s, rv):
    _nargs(tr, node, 0, 1)
    elem_t = rv.type.element()

    def build(vs, s1):
        old = rv.text
        if not vs:
            value = V(f"{p(old)}[Len({old})]", elem_t)
            fail = f"{p(old)} = << >>"

            def new(o):
                return f"SubSeq({o}, 1, Len({o}) - 1)"
        else:
            iv, inode = vs[0], node.args[0]
            lit = literal_int(inode)
            if lit == 0:
                value = V(f"Head({old})", elem_t)

                def new(o):
                    return f"Tail({o})"
            else:
                idx = tr.index_text(old, iv, inode)
                value = V(f"{p(old)}[{idx}]", elem_t)

                def new(o):
                    i = tr.index_text(o, iv, inode)
                    return f"SubSeq({o}, 1, {p(i)} - 1) \\o SubSeq({o}, {p(i)} + 1, Len({o}))"
            fail = tr.out_of_range(old, iv, inode)
        out = []
        for st in tr.may_fail(s1, "IndexError", fail):
            if st.exc:
                out.append((st, None))
            else:
                out.extend(mutate(tr, node.func.value, st, new, value))
        return out
    return _with_args(tr, node, s, build)


def _l_sort(tr, node, s, rv):
    _nargs(tr, node, 0)
    key_node = _keyword(node, "key")
    reverse = _reverse_flag(tr, node)
    elem_t = rv.type.element()
    key = KeyFn(tr, key_node, elem_t) if key_node is not None else None
    return mutate(tr, node.func.value, s, lambda old: sort_text(tr, old, elem_t, key, reverse))


def _l_reverse(tr, node, s, rv):
    _nargs(tr, node, 0)
    return mutate(tr, node.func.value, s, lambda old: f"{tr.ctx.lib.use('PyReversed')}({old})")


def _l_index(tr, node, s, rv):
    _nargs(tr, node, 1)

    def build(vs, s1):
        lib = tr.ctx.lib
        fail = f"{p(vs[0].text)} \\notin {lib.use('PyElems')}({rv.text})"
        return [(x, None if x.exc else V(f"{lib.use('PyIndex')}({rv.text}, {vs[0].text})", INT))
                for x in tr.may_fail(s1, "ValueError", fail)]
    return _with_args(tr, node, s, build)


def _l_count(tr, node, s, rv):
    _nargs(tr, node, 1)
    return _with_args(tr, node, s, lambda vs, s1: V(f"{tr.ctx.lib.use('PyCount')}({rv.text}, {vs[0].text})", INT))


def _copy(tr, node, s, rv):
    _nargs(tr, node, 0)
    return [(s, rv)]


LIST_METHODS = {"append": _l_append, "extend": _l_extend, "pop": _l_pop, "sort": _l_sort,
                "reverse": _l_reverse, "index": _l_index, "count": _l_count, "copy": _copy}
TUPLE_METHODS = {"index": _l_index, "count": _l_count}


def _s_add(tr, node, s, rv):
    _nargs(tr, node, 1)
    return _with_args(tr, node, s, lambda vs, s1: mutate(tr, node.func.value, s1,
                                                         lambda old: f"{p(old)} \\cup {{{vs[0].text}}}"))


def _s_discard(tr, node, s, rv):
    _nargs(tr, node, 1)
    if node.func.attr == "remove":
        tr.ctx.warn(SET_REMOVE_WARNING)
    return _with_args(tr, node, s, lambda vs, s1: mutate(tr, node.func.value, s1,
                                                         lambda old: f"{p(old)} \\ {{{vs[0].text}}}"))


def _s_update(tr, node, s, rv):
    _nargs(tr, node, 1)
    return _with_args(tr, node, s, lambda vs, s1: mutate(tr, node.func.value, s1,
                                                         lambda old: f"{p(old)} \\cup {p(as_set(tr, vs[0]))}"))


def _s_op(op):
    def handler(tr, node, s, rv):
        _nargs(tr, node, 1)
        return _with_args(tr, node, s, lambda vs, s1: V(f"{p(rv.text)} {op} {p(as_set(tr, vs[0]))}", rv.type))
    return handler


SET_METHODS = {"add": _s_add, "remove": _s_discard, "discard": _s_discard, "update": _s_update,
               "union": _s_op("\\cup"), "intersection": _s_op("\\cap"),
               "difference": _s_op("\\"), "copy": _copy}


def _default_arg(tr, vs, i):
    if len(vs) > i:
        return vs[i].text
    tr.ctx.uses_none = True
    return "PyNone"


def _d_get(tr, node, s, rv):
    _nargs(tr, node, 1, 2)
    return _with_args(tr, node, s, lambda vs, s1: V(
        f"IF {p(vs[0].text)} \\in DOMAIN {p(rv.text)} THEN {p(rv.text)}[{vs[0].text}] ELSE {_default_arg(tr, vs, 1)}",
        rv.type.elem or UNKNOWN))


def _d_pop(tr, node, s, rv):
    _nargs(tr, node, 1, 2)

    def build(vs, s1):
        k = vs[0].text
        lib = tr.ctx.lib
        lib.use("Remove")
        if len(vs) == 2:
            value = V(f"IF {p(k)} \\in DOMAIN {p(rv.text)} THEN {p(rv.text)}[{k}] ELSE {vs[1].text}",
                      rv.type.elem or UNKNOWN)
            return mutate(tr, node.func.value, s1, lambda old: f"Remove({old}, {k})", value)
        value = V(f"{p(rv.text)}[{k}]", rv.type.elem or UNKNOWN)
        out = []
        for st in tr.may_fail(s1, "KeyError", f"{p(k)} \\notin DOMAIN {p(rv.text)}"):
            if st.exc:
                out.append((st, None))
            else:
                out.extend(mutate(tr, node.func.value, st, lambda old: f"Remove({old}, {k})", value))
        return out
    return _with_args(tr, node, s, build)


def _d_setdefault(tr, node, s, rv):
    _nargs(tr, node, 1, 2)

    def build(vs, s1):
        k = vs[0].text
        default = _default_arg(tr, vs, 1)
        tr.ctx.lib.use("Put")
        value = V(f"IF {p(k)} \\in DOMAIN {p(rv.text)} THEN {p(rv.text)}[{k}] ELSE {default}",
                  rv.type.elem or UNKNOWN)
        return mutate(tr, node.func.value, s1,
                      lambda old: f"IF {p(k)} \\in DOMAIN {p(old)} THEN {old} ELSE Put({old}, {k}, {default})",
                      value)
    return _with_args(tr, node, s, build)


def _d_update(tr, node, s, rv):
    _nargs(tr, node, 1)

    def build(vs, s1):
        other = vs[0]
        lib = tr.ctx.lib
        if other.type.kind != "dict":
            seq, _ = as_sequence(tr, other, node)
            text = f"{lib.use('PyDict')}({seq})"
        else:
            text = other.text
        return mutate(tr, node.func.value, s1, lambda old: f"{lib.use('PyMerge')}({old}, {text})")
    return _with_args(tr, node, s, build)


def _d_keys(tr, node, s, rv):
    _nargs(tr, node, 0)
    return [(s, V(f"DOMAIN {p(rv.text)}", set_of(rv.type.key)))]


def _d_values(tr, node, s, rv):
    _nargs(tr, node, 0)
    return [(s, V(f"{tr.ctx.lib.use('PyValues')}({rv.text})", list_of(rv.type.elem)))]


def _d_items(tr, node, s, rv):
    _nargs(tr, node, 0)
    return [(s, V(f"{tr.ctx.lib.use('PyItems')}({rv.text})",
                  list_of(tuple_of([rv.type.key or UNKNOWN, rv.type.elem or UNKNOWN]))))]


DICT_METHODS = {"get": _d_get, "pop": _d_pop, "setdefault": _d_setdefault, "update": _d_update,
                "keys": _d_keys, "values": _d_values, "items": _d_items, "copy": _copy}


def _str_simple(helper, result_t, nargs):
    def handler(tr, node, s, rv):
        _nargs(tr, node, nargs)
        lib = tr.ctx.lib

        def build(vs, s1):
            args = ", ".join([rv.text] + [v.text for v in vs])
            return V(f"{lib.use(helper)}({args})", result_t)
        return _with_args(tr, node, s, build)
    return handler


def _str_strip(tr, node, s, rv):
    _nargs(tr, node, 0, 1)
    lib = tr.ctx.lib

    def build(vs, s1):
        chars = f"{lib.use('PyElems')}({vs[0].text})" if vs else lib.use("PyWhitespace")
        return V(f"{lib.use('PyStrip')}({rv.text}, {chars})", STR)
    return _with_args(tr, node, s, build)


def _str_split(tr, node, s, rv):
    _nargs(tr, node, 0, 1)
    lib = tr.ctx.lib

    def build(vs, s1):
        if vs and vs[0].type.kind != "none":
            return V(f"{lib.use('PySplit')}({rv.text}, {vs[0].text})", list_of(STR))
        return V(f"{lib.use('PySplitWs')}({rv.text})", list_of(STR))
    return _with_args(tr, node, s, build)


def _str_join(tr, node, s, rv):
    _nargs(tr, node, 1)
    lib = tr.ctx.lib

    def build(vs, s1):
        seq, _ = as_sequence(tr, vs[0], node)
        return V(f"{lib.use('PyJoin')}({rv.text}, {seq})", STR)
    return _with_args(tr, node, s, build)


def _str_case(helper):
    def handler(tr, node, s, rv):
        _nargs(tr, node, 0)
        return [(s, V(f"{tr.ctx.lib.use(helper)}({rv.text})", STR))]
    return handler


STR_METHODS = {
    "upper": _str_case("PyUpper"), "lower": _str_case("PyLower"), "strip": _str_strip,
    "split": _str_split, "join": _str_join, "replace": _str_simple("PyReplace", STR, 2),
    "find": _str_simple("PyFind", INT, 1), "startswith": _str_simple("PyStartsWith", BOOL, 1),
    "endswith": _str_simple("PyEndsWith", BOOL, 1), "count": _str_simple("PyStrCount", INT, 1),
}


# ---------------------------------------------------------------------------- tagged functions

def _helper_call(tr: ExprTranslator, node: ast.Call, s: S):
    ctx = tr.ctx
    name = node.func.id
    info = ctx.helper_info(name, node)
    if node.keywords:
        tr.error(f"TypeError: keyword arguments are not supported by pytla in calls to {name}().", node)
    n = len(node.args)
    if n > len(info.params) or n < len(info.params) - len(info.defaults):
        tr.error(f"TypeError: {name}() takes {len(info.params)} positional arguments but "
                 f"{n} were given", node)

    def build(vs, s1):
        args = [v.text for v in vs]
        for i in range(n, len(info.params)):
            args.append(python_to_tla(info.defaults[info.params[i]]))
        key = "<<" + ", ".join(args) + ">>"
        call = f"{info.table}[{key}]"
        if not info.mutated:
            return V(call, info.result_type)
        value = V(f"{call}[1]", info.result_type)
        states = [s1]
        for slot, pos in enumerate(info.mutated):
            if pos >= n or not is_lvalue(tr, node.args[pos]):
                continue
            new_states = []
            for st in states:
                new_states.extend(update_lvalue(tr, node.args[pos],
                                                lambda old, x, slot=slot: [(x, f"{call}[{slot + 2}]")], st))
            states = new_states
        return [(x, None if x.exc else value) for x in states]
    return tr.lift(node.args, s, build)
