"""Static analysis of one function: line numbers, scopes and variable types."""
from __future__ import annotations

import ast
import builtins
import io
import tokenize
from dataclasses import dataclass, field

from .errors import SourceInfo
from .types import (BOOL, INT, NONE, STR, UNKNOWN, T, dict_of, list_of, set_of,
                    tuple_of, type_of_value, unify)

SEMICOLON_ERROR = ("SyntaxError: semicolons are not supported by pytla; put each statement "
                   "on its own line.")

MUTATING_METHODS = {"append", "extend", "pop", "sort", "reverse", "insert", "remove", "add",
                    "discard", "update", "setdefault", "clear", "popitem"}


def is_docstring(stmt: ast.stmt) -> bool:
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def function_body(fn: ast.FunctionDef) -> list[ast.stmt]:
    body = fn.body
    if body and is_docstring(body[0]):
        body = body[1:]
    return body


@dataclass
class Numbering:
    """Line numbers of the statements of one function."""
    number: dict[int, int] = field(default_factory=dict)         # id(node) -> n
    headers: dict[tuple[int, str], int] = field(default_factory=dict)  # (id(node), what) -> n
    listing: list[tuple[int, str]] = field(default_factory=list)       # (n, source text)
    returns: dict[int, int] = field(default_factory=dict)        # id(Return) -> r

    def of(self, node: ast.AST) -> int:
        return self.number[id(node)]

    @property
    def end_code(self) -> int:
        return -(len(self.returns) + 1)


def _find_header(source: SourceInfo, start: int, stop: int, keyword: str) -> str:
    for lineno in range(start, stop + 1):
        text = source.line_text(lineno)
        if text is not None and text.strip().startswith(keyword):
            return text.strip()
    return keyword + ":"


def _source_text(source: SourceInfo, node: ast.AST) -> str:
    text = source.line_text(node.lineno) or ""
    text = text.strip()
    if getattr(node, "end_lineno", node.lineno) != node.lineno and not hasattr(node, "body"):
        text += " ..."
    return text


def is_elif(source: SourceInfo, node: ast.If) -> bool:
    if len(node.orelse) != 1 or not isinstance(node.orelse[0], ast.If):
        return False
    text = source.line_text(node.orelse[0].lineno) or ""
    return text.strip().startswith("elif")


def number_function(fn: ast.FunctionDef, source: SourceInfo) -> Numbering:
    num = Numbering()
    counter = [0]

    def take(node, text, key=None):
        counter[0] += 1
        if key is None:
            num.number[id(node)] = counter[0]
        else:
            num.headers[(id(node), key)] = counter[0]
        num.listing.append((counter[0], text))
        return counter[0]

    def header(node, key, body_end, next_start, keyword):
        take(node, _find_header(source, body_end + 1, next_start, keyword), key)

    def block(stmts):
        for st in stmts:
            visit(st)

    def visit(st):
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st is not fn:
            return
        if isinstance(st, ast.Return):
            num.returns[id(st)] = len(num.returns) + 1
        take(st, _source_text(source, st))
        if isinstance(st, ast.If):
            block(st.body)
            node = st
            while True:
                if is_elif(source, node):
                    elif_node = node.orelse[0]
                    take(elif_node, _source_text(source, elif_node))
                    block(elif_node.body)
                    node = elif_node
                    continue
                if node.orelse:
                    header(node, "else", node.body[-1].end_lineno, node.orelse[0].lineno, "else")
                    block(node.orelse)
                break
        elif isinstance(st, (ast.While, ast.For, ast.AsyncFor)):
            block(st.body)
            if st.orelse:
                header(st, "else", st.body[-1].end_lineno, st.orelse[0].lineno, "else")
                block(st.orelse)
        elif isinstance(st, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            block(st.body)
            last = st.body[-1].end_lineno
            for i, h in enumerate(st.handlers):
                take(h, _source_text(source, h), None)
                block(h.body)
                last = h.body[-1].end_lineno
            if st.orelse:
                header(st, "else", last, st.orelse[0].lineno, "else")
                block(st.orelse)
                last = st.orelse[-1].end_lineno
            if st.finalbody:
                header(st, "finally", last, st.finalbody[0].lineno, "finally")
                block(st.finalbody)
        elif isinstance(st, ast.Match):
            for case in st.cases:
                take(case, (source.line_text(case.pattern.lineno) or "case").strip())
                block(case.body)
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            block(st.body)

    block(function_body(fn))
    return num


def find_semicolon(source: SourceInfo) -> int | None:
    """File line number of the first semicolon outside strings and comments, if any."""
    text = "".join(line[source.indent:] if line[:source.indent].isspace() else line.lstrip()
                   for line in source.lines)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.OP and tok.string == ";":
                return source.first_line + tok.start[0] - 1
    except (tokenize.TokenError, IndentationError):
        return None
    return None


def lvalue_root(node: ast.AST) -> str | None:
    """The variable a store into `node` changes: xs for xs[i][j]."""
    while isinstance(node, ast.Subscript):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


@dataclass
class Scope:
    params: list[str]
    assigned: list[str]          # every name bound in the body, in order
    declared_global: set[str]
    reads: set[str]
    mutated: set[str]            # roots of item stores, del x[k] and mutating methods
    nested: dict[str, ast.FunctionDef]
    calls: list[ast.Call]

    @property
    def locals(self) -> list[str]:
        return [n for n in self.assigned
                if n not in self.params and n not in self.declared_global and n not in self.nested]


class _ScopeVisitor(ast.NodeVisitor):
    def __init__(self, root):
        self.root = root
        self.assigned: list[str] = []
        self.declared: set[str] = set()
        self.reads: set[str] = set()
        self.mutated: set[str] = set()
        self.nested: dict[str, ast.FunctionDef] = {}
        self.calls: list[ast.Call] = []

    def _bind(self, name):
        if name not in self.assigned:
            self.assigned.append(name)

    def visit_FunctionDef(self, node):
        if node is self.root:
            self.generic_visit(node)
        else:
            self.nested[node.name] = node
            for d in node.decorator_list:
                self.visit(d)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        inner = _ScopeVisitor(node)
        inner.visit(node.body)
        params = {a.arg for a in node.args.args}
        self.reads |= inner.reads - params

    def visit_Global(self, node):
        self.declared.update(node.names)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self._bind(node.id)
        elif isinstance(node.ctx, ast.Load):
            self.reads.add(node.id)

    def visit_Subscript(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            root = lvalue_root(node)
            if root:
                self.mutated.add(root)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Name):
            self._bind(node.target.id)
            self.reads.add(node.target.id)
        else:
            root = lvalue_root(node.target)
            if root:
                self.mutated.add(root)
        self.visit(node.value)
        if not isinstance(node.target, ast.Name):
            self.visit(node.target)

    def visit_Call(self, node):
        self.calls.append(node)
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in MUTATING_METHODS:
            root = lvalue_root(f.value)
            if root:
                self.mutated.add(root)
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        self._bind(node.target.id)
        self.visit(node.value)

    def visit_MatchAs(self, node):
        if node.name:
            self._bind(node.name)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.name:
            self._bind(node.name)
        self.generic_visit(node)


def analyse_scope(fn: ast.FunctionDef) -> Scope:
    v = _ScopeVisitor(fn)
    for st in function_body(fn):
        v.visit(st)
    params = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
    return Scope(params, v.assigned, v.declared, v.reads, v.mutated, v.nested, v.calls)


# ---------------------------------------------------------------------------- types

_BUILTIN_RESULT = {"len": INT, "abs": INT, "sum": INT, "ord": INT, "int": INT,
                   "str": STR, "chr": STR, "bool": BOOL, "any": BOOL, "all": BOOL,
                   "isinstance": BOOL}

_STR_METHODS = {"upper": STR, "lower": STR, "strip": STR, "replace": STR, "join": STR,
                "find": INT, "count": INT, "startswith": BOOL, "endswith": BOOL,
                "split": list_of(STR), "index": INT}


class TypeEnv:
    """Infers static types of expressions from the types of names."""

    def __init__(self, names: dict[str, T], helper_results: dict[str, T] | None = None):
        self.names = names
        self.helper_results = helper_results or {}

    def of(self, node: ast.AST | None) -> T:
        if node is None:
            return NONE
        m = getattr(self, "_" + type(node).__name__, None)
        return m(node) if m else UNKNOWN

    def _Constant(self, n):
        return type_of_value(n.value) if not isinstance(n.value, float) else UNKNOWN

    def _Name(self, n):
        return self.names.get(n.id, UNKNOWN)

    def _JoinedStr(self, n):
        return STR

    def _List(self, n):
        return list_of(unify([self.of(e) for e in n.elts]))

    def _Tuple(self, n):
        return tuple_of([self.of(e) for e in n.elts])

    def _Set(self, n):
        return set_of(unify([self.of(e) for e in n.elts]))

    def _Dict(self, n):
        return dict_of(unify([self.of(k) for k in n.keys if k is not None]),
                       unify([self.of(v) for v in n.values]))

    def _NamedExpr(self, n):
        return self.of(n.value)

    def _BoolOp(self, n):
        types = [self.of(v) for v in n.values]
        if all(t.kind == "bool" for t in types):
            return BOOL
        return unify(types)

    def _Compare(self, n):
        return BOOL

    def _UnaryOp(self, n):
        if isinstance(n.op, ast.Not):
            return BOOL
        return INT

    def _BinOp(self, n):
        left, right = self.of(n.left), self.of(n.right)
        if isinstance(n.op, ast.Add):
            if left.is_seq:
                return T(left.kind, unify([left.element(), right.element()])) \
                    if left.kind != "str" else STR
            return INT if left.kind in ("int", "unknown", "bool") else left
        if isinstance(n.op, ast.Mult):
            if left.is_seq:
                return left if left.kind == "str" else T(left.kind, left.element())
            if right.is_seq:
                return right if right.kind == "str" else T(right.kind, right.element())
            return INT
        if isinstance(n.op, (ast.Sub, ast.BitAnd, ast.BitOr, ast.BitXor)) and left.kind == "set":
            return left
        return INT

    def _Subscript(self, n):
        base = self.of(n.value)
        if isinstance(n.slice, ast.Slice):
            return base
        if base.kind == "str":
            return STR
        index = None
        if isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, int):
            index = n.slice.value
        return base.at(index)

    def _Call(self, n):
        f = n.func
        if isinstance(f, ast.Name):
            name = f.id
            if name in self.helper_results:
                return self.helper_results[name]
            if name in _BUILTIN_RESULT:
                return _BUILTIN_RESULT[name]
            arg = self.of(n.args[0]) if n.args else UNKNOWN
            if name in ("min", "max"):
                if len(n.args) == 1:
                    return arg.element()
                return unify([self.of(a) for a in n.args])
            if name in ("sorted", "reversed"):
                return list_of(arg.element() if arg.kind != "str" else STR)
            if name == "list":
                return list_of(arg.element() if arg.known else UNKNOWN) if n.args else list_of(UNKNOWN)
            if name == "tuple":
                return T("tuple", arg.element() if arg.known else UNKNOWN)
            if name == "set":
                return set_of(arg.element() if n.args else UNKNOWN)
            if name == "dict":
                if n.args and arg.element().kind == "tuple" and arg.element().items:
                    items = arg.element().items
                    return dict_of(items[0], items[1] if len(items) > 1 else UNKNOWN)
                if n.args and arg.kind == "dict":
                    return arg
                return dict_of(UNKNOWN, UNKNOWN)
            return UNKNOWN
        if isinstance(f, ast.Attribute):
            recv = self.of(f.value)
            m = f.attr
            if recv.kind == "str" and m in _STR_METHODS:
                return _STR_METHODS[m]
            if recv.kind in ("list", "tuple"):
                if m == "pop":
                    return recv.element()
                if m in ("index", "count"):
                    return INT
                if m == "copy":
                    return recv
                return NONE
            if recv.kind == "set":
                if m in ("union", "intersection", "difference", "copy"):
                    return recv
                return NONE
            if recv.kind == "dict":
                if m in ("get", "pop", "setdefault"):
                    return recv.elem or UNKNOWN
                if m == "keys":
                    return set_of(recv.key)
                if m == "values":
                    return list_of(recv.elem)
                if m == "items":
                    return list_of(tuple_of([recv.key or UNKNOWN, recv.elem or UNKNOWN]))
                if m == "copy":
                    return recv
                return NONE
        return UNKNOWN


def infer_locals(fn: ast.FunctionDef, env: TypeEnv, names: list[str]) -> tuple[dict[str, T], dict[str, T]]:
    """(default types, operation types) of the locals of fn.

    The default type comes from the first assignment in source order; the operation
    type from the first assignment of a value that is not None.
    """
    first: dict[str, T] = {}
    op: dict[str, T] = {}
    wanted = set(names)

    def record(name, t):
        if name not in wanted:
            return
        if name not in first:
            first[name] = t
            env.names.setdefault(name, t)
        if t.known and name not in op:
            op[name] = t
            env.names[name] = t

    def bind(target, t, value=None):
        if isinstance(target, ast.Name):
            record(target.id, t)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for i, elt in enumerate(target.elts):
                if isinstance(value, (ast.Tuple, ast.List)) and i < len(value.elts):
                    bind(elt, env.of(value.elts[i]), value.elts[i])
                else:
                    bind(elt, t.at(i))

    def refine(name, elem=None, key=None):
        """Fill in unknown element/key types of an empty collection from later use."""
        t = env.names.get(name)
        if name not in wanted or t is None or t.kind not in ("list", "set", "dict", "tuple"):
            return
        new_elem = t.elem if t.elem is not None and t.elem.known else elem
        new_key = t.key
        if t.kind == "dict" and (t.key is None or not t.key.known):
            new_key = key
        refined = T(t.kind, new_elem or UNKNOWN, new_key if t.kind == "dict" else None, t.items)
        if refined != t:
            env.names[name] = refined
            op[name] = refined

    class V(ast.NodeVisitor):
        def visit_Subscript(self, node):
            if isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name):
                base = env.names.get(node.value.id)
                if base is not None and base.kind == "dict":
                    refine(node.value.id, key=env.of(node.slice))
            self.generic_visit(node)

        def visit_Call(self, node):
            f = node.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and node.args:
                arg = env.of(node.args[0])
                if f.attr in ("append", "add"):
                    refine(f.value.id, elem=arg)
                elif f.attr in ("extend", "update") and arg.kind != "dict":
                    refine(f.value.id, elem=arg.element())
            self.generic_visit(node)

        def visit_FunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Lambda(self, node):
            pass

        def visit_Assign(self, node):
            self.visit(node.value)
            t = env.of(node.value)
            for target in node.targets:
                bind(target, t, node.value)
                if isinstance(target, ast.Subscript):
                    self.visit(target)
                    if isinstance(target.value, ast.Name):
                        base = env.names.get(target.value.id)
                        if base is not None and base.kind == "dict":
                            refine(target.value.id, elem=t)
                        elif base is not None and base.kind == "list":
                            refine(target.value.id, elem=t)

        def visit_AnnAssign(self, node):
            if node.value is not None:
                self.visit(node.value)
                bind(node.target, env.of(node.value), node.value)

        def visit_AugAssign(self, node):
            self.visit(node.value)
            if isinstance(node.target, ast.Name):
                current = env.names.get(node.target.id, UNKNOWN)
                if not current.known:
                    current = env.of(node.value) if env.of(node.value).known else INT
                record(node.target.id, current)

        def visit_For(self, node):
            bind(node.target, INT)
            self.generic_visit(node)

        def visit_NamedExpr(self, node):
            self.visit(node.value)
            record(node.target.id, env.of(node.value))

        def visit_Match(self, node):
            self.visit(node.subject)
            subject = env.of(node.subject)
            for case in node.cases:
                for sub in ast.walk(case.pattern):
                    if isinstance(sub, ast.MatchAs) and sub.name:
                        record(sub.name, subject)
                if case.guard:
                    self.visit(case.guard)
                for st in case.body:
                    self.visit(st)

    visitor = V()
    for st in function_body(fn):
        visitor.visit(st)
    for name in names:
        if name not in first:
            first[name] = INT
            env.names.setdefault(name, INT)
        if name not in op:
            op[name] = first[name] if first[name].known else INT
            env.names[name] = op[name]
    return first, op


def exception_class(name: str):
    cls = getattr(builtins, name, None)
    if isinstance(cls, type) and issubclass(cls, BaseException):
        return cls
    return None
