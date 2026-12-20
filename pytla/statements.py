"""Python statements to TLA+ line definitions."""
from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field, replace
from typing import Callable

from .analysis import (Numbering, Scope, TypeEnv, analyse_scope, exception_class,
                       function_body, infer_locals, is_elif, number_function)
from .calls import ITER_ERROR, update_lvalue
from .errors import SourceInfo, TranslationError
from .expressions import (FILE_ERROR, GENERATOR_ERROR, ExprTranslator, S, V, conj,
                          literal_int, neg, p)
from .naming import reserved_name_error
from .types import INT, UNKNOWN, T, type_of_value

FOR_ERROR = ("SyntaxError: only 'for i in range(...)' loops are supported by pytla; loop "
             "over indices instead (for i in range(len(x))).")
RANGE_ZERO = "ValueError: range() arg 3 must not be zero"
ASSERT_MUTATION = ("SyntaxError: mutation inside an assert condition is not supported by "
                   "pytla; perform the mutation on its own line first.")
CHAIN_ERROR = ("SyntaxError: chained assignment where an indexed target uses another target "
               "of the same chain is not supported by pytla; split it into separate assignments.")
DEL_VAR_ERROR = ("SyntaxError: 'del' of a variable is not supported by pytla; only "
                 "'del x[i]' and 'del d[k]' are.")
NONLOCAL_ERROR = ("SyntaxError: 'nonlocal' is not supported by pytla; pass values in as "
                  "parameters instead.")
CLASS_ERROR = "SyntaxError: classes are not supported by pytla."
IMPORT_ERROR = "ImportError: imports are not supported inside a pytla function."
MATCH_ERROR = ("SyntaxError: sequence, mapping and class patterns are not supported by pytla; "
               "use literal, capture or wildcard patterns instead.")
ALIAS_WARNING = "aliasing is not supported by pytla; {ys} will not be modified if {xs} is modified."


# ---------------------------------------------------------------------------- control targets

@dataclass(eq=False)
class FinallyFrame:
    number: int
    entry: "Target"
    var: str
    exits: list = field(default_factory=list)

    def exit(self, target: "Target") -> "Target":
        for i, t in enumerate(self.exits):
            if t.same(target):
                code = i + 1
                break
        else:
            self.exits.append(target)
            code = len(self.exits)
        return replace(self.entry, sets=self.entry.sets + ((self, code),))


@dataclass
class Target:
    pc: int | None = None
    extras: Callable | None = None
    sets: tuple = ()
    dispatch: FinallyFrame | None = None

    def same(self, other: "Target") -> bool:
        return (self.pc == other.pc and (self.extras is None) == (other.extras is None)
                and self.dispatch is other.dispatch
                and [(f.number, c) for f, c in self.sets] == [(f.number, c) for f, c in other.sets])


@dataclass
class LoopFrame:
    cont: Target
    brk: Target


@dataclass
class TryFrame:
    handlers: list   # (exception classes or None for bare except, entry Target)

    def match(self, exc_name: str) -> Target | None:
        raised = exception_class(exc_name)
        for classes, target in self.handlers:
            if classes is None:
                return target
            if raised is not None and any(issubclass(raised, c) for c in classes):
                return target
        return None


@dataclass
class HandlerFrame:
    exc: str


@dataclass
class Action:
    label: str
    state: S
    target: Target


@dataclass
class LineDef:
    number: int
    comment: str
    actions: list[Action] = field(default_factory=list)

    def add(self, label: str, state: S | None, target: Target):
        if state is not None:
            self.actions.append(Action(label, state, target))


@dataclass
class HelperInfo:
    table: str
    params: list[str]
    defaults: dict
    mutated: list[int]
    result_type: T


@dataclass
class CheckDef:
    name: str
    comment: str | None
    text: str
    lines: list[int] | None = None


class ModuleState:
    """State shared by every function written into one module."""

    def __init__(self, lib, fresh, warnings: list[str]):
        self.lib = lib
        self.fresh = fresh
        self.warnings = warnings
        self.uses_none = False

    def warn(self, message: str):
        if message not in self.warnings:
            self.warnings.append(message)


# ---------------------------------------------------------------------------- translator

class FunctionTranslator:
    """Translates one function into line definitions.

    proc: True when the function runs as one or more processes of a concurrent spec;
    variables are then functions over processes, read as x[self].
    """

    def __init__(self, *, name: str, node: ast.FunctionDef, source: SourceInfo, spec,
                 module_globals: dict, module: ModuleState, helpers: dict[str, HelperInfo],
                 tagged_names: set[str], shared: set[str], consts: set[str],
                 proc: bool = False, prefix: str = "", names: dict[str, str] | None = None):
        self.name = name
        self.node = node
        self.source = source
        self.spec = spec
        self.globals = module_globals
        self.module = module
        self.lib = module.lib
        self.helpers = helpers
        self.tagged_names = tagged_names
        self.proc = proc
        self.prefix = prefix
        self.names = names if names is not None else {}
        self.subst: dict[str, str] = {}
        self.no_catch = False
        self.frames: list = []
        self.lines: list[LineDef] = []
        self.checks: list[CheckDef] = []
        self.finally_frames: list[FinallyFrame] = []

        self.num: Numbering = number_function(node, source)
        self.scope: Scope = analyse_scope(node)
        self.params = [p_ for p_ in self.scope.params]
        self.shared = shared
        self.consts = consts
        self.locals = [n for n in self.scope.locals if n not in shared]

        names_types: dict[str, T] = {}
        for pname in self.params:
            if pname == "pid":
                names_types[pname] = INT
            else:
                names_types[pname] = spec.domains[pname].type
        for g in shared | consts:
            if g in module_globals:
                names_types[g] = type_of_value(module_globals[g])
        self.types = TypeEnv(names_types, {k: v.result_type for k, v in helpers.items()})
        self.default_types, _ = infer_locals(node, self.types, self.locals)
        self.tr = ExprTranslator(self)

    # ------------------------------------------------------------------ context API
    def error(self, message: str, node: ast.AST | None = None):
        raise TranslationError(message, node, self.source)

    def warn(self, message: str):
        self.module.warn(message)

    @property
    def uses_none(self):
        return self.module.uses_none

    @uses_none.setter
    def uses_none(self, value):
        self.module.uses_none = self.module.uses_none or value

    def fresh(self, hint: str) -> str:
        return self.module.fresh(hint)

    def tla(self, name: str) -> str:
        return self.names[name]

    def var_kind(self, name: str) -> str | None:
        if name in self.params:
            return "param"
        if name in self.locals or name in self._finally_names():
            return "local"
        if name in self.shared:
            return "shared"
        if name in self.consts:
            return "const"
        if name in self.helpers or name in self.scope.nested:
            return "helper"
        if name in self.globals:
            value = self.globals[name]
            if callable(value):
                return None
            return "const"
        if hasattr(builtins, name):
            return "builtin"
        return None

    def _finally_names(self):
        return {f.var for f in self.finally_frames}

    def is_builtin(self, name: str) -> bool:
        return hasattr(builtins, name)

    def is_untagged_function(self, name: str) -> bool:
        value = self.globals.get(name)
        return callable(value) and not hasattr(value, "__tla__") and name not in self.tagged_names

    def var_type(self, name: str) -> T:
        return self.types.names.get(name, UNKNOWN)

    def var_text(self, name: str) -> str:
        kind = self.var_kind(name)
        tname = self.names[name]
        if self.proc and kind in ("param", "local"):
            return f"{tname}[self]"
        return tname

    def check_assignable(self, name: str, node):
        kind = self.var_kind(name)
        if kind in ("param", "local", "shared"):
            return
        if kind == "helper":
            self.error(f"SyntaxError: assigning to the function name '{name}' is not supported by pytla.", node)
        self.error(f"NameError: cannot assign to '{name}' here.", node)

    def helper_info(self, name: str, node) -> HelperInfo:
        if name not in self.helpers:
            self.error(f"TypeError: {name}() must be tagged with @tla to be called from a "
                       f"pytla function.", node)
        return self.helpers[name]

    def catches(self, exc: str) -> bool:
        if self.no_catch:
            return False
        for frame in reversed(self.frames):
            if isinstance(frame, TryFrame) and frame.match(exc):
                return True
        return False

    # ------------------------------------------------------------------ routing
    def route(self, kind: str, payload=None) -> Target | None:
        # Where a return/break/continue/exception goes.  Every enclosing `finally` between
        # here and the destination runs first: the jump enters the innermost finally block,
        # recording (in its finally<n> variable) which exit to take when that block ends;
        # its exit leads to the next finally out, and so on until the destination.
        detours = []
        final = None
        for frame in reversed(self.frames):
            if kind in ("break", "continue") and isinstance(frame, LoopFrame):
                final = frame.brk if kind == "break" else frame.cont
                break
            if kind == "exc" and isinstance(frame, TryFrame):
                final = frame.match(payload)
                if final is not None:
                    break
            if isinstance(frame, FinallyFrame):
                detours.append(frame)
        else:
            if kind == "return":
                final = Target(-payload)
        if final is None:
            return None
        t = final
        for frame in reversed(detours):
            t = frame.exit(t)
        return t

    def exc_target(self, exc: str) -> Target:
        t = self.route("exc", exc)
        assert t is not None
        return t

    # ------------------------------------------------------------------ driver
    def translate(self):
        body = function_body(self.node)
        for name in list(self.scope.assigned) + self.params:
            if name.startswith("py_"):
                self.error(reserved_name_error(name), self.node)
        end = Target(self.num.end_code)
        self.block(body, end)
        self.entry = self.entry_of(body, end)
        self._user_checks()

    def entry_of(self, stmts: list[ast.stmt], nxt: Target) -> Target:
        for i, st in enumerate(stmts):
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(st, ast.Try):
                return self.entry_of(st.body, self.entry_of(stmts[i + 1:], nxt))
            if isinstance(st, ast.For):
                return self.for_entry(st)
            return Target(self.num.of(st))
        return nxt

    def block(self, stmts: list[ast.stmt], nxt: Target):
        for i, st in enumerate(stmts):
            after = self.entry_of(stmts[i + 1:], nxt)
            self.stmt(st, after)

    def stmt(self, st: ast.stmt, nxt: Target):
        method = getattr(self, "st_" + type(st).__name__, None)
        if method is None:
            self.error(f"SyntaxError: '{type(st).__name__}' statements are not supported by pytla.", st)
        method(st, nxt)

    def comment(self, node) -> str:
        n = self.num.of(node)
        for number, text in self.num.listing:
            if number == n:
                return text
        return ""

    def simple(self, st, states: list[S], nxt: Target):
        line = LineDef(self.num.of(st), self.comment(st))
        for s in states:
            if s.exc:
                line.add("", s, self.exc_target(s.exc))
            else:
                line.add("", s, nxt)
        self.lines.append(line)

    def states_of(self, paths) -> list[S]:
        return [s for s, _ in paths]

    # ------------------------------------------------------------------ simple statements
    def st_Pass(self, st, nxt):
        self.simple(st, [S()], nxt)

    st_Global = st_Pass

    def st_Nonlocal(self, st, nxt):
        self.error(NONLOCAL_ERROR, st)

    def st_Expr(self, st, nxt):
        v = st.value
        if isinstance(v, (ast.Yield, ast.YieldFrom, ast.Await)):
            self.error(GENERATOR_ERROR, st)
        if isinstance(v, ast.Constant) and (v.value is Ellipsis or isinstance(v.value, str)):
            self.simple(st, [S()], nxt)
            return
        self.simple(st, self.states_of(self.tr.ev(v, S())), nxt)

    def _check_chain(self, st: ast.Assign):
        if len(st.targets) < 2:
            return
        names = set()
        for t in st.targets:
            for n in ast.walk(t):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    names.add(n.id)
        for t in st.targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Subscript):
                    used = {n.id for n in ast.walk(sub.slice) if isinstance(n, ast.Name)}
                    used |= {n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)
                             and n is not sub.value}
                    if used & names:
                        self.error(CHAIN_ERROR, st)

    def _alias_warning(self, value: ast.AST, target: ast.AST):
        if isinstance(value, ast.Name) and isinstance(target, ast.Name):
            t = self.types.of(value)
            kind = self.var_kind(value.id)
            if t.kind in ("list", "set", "dict") and kind in ("param", "local", "shared", "const"):
                self.warn(ALIAS_WARNING.format(ys=target.id, xs=value.id))

    def store(self, target, v: V, s: S, bind: bool) -> list[S]:
        if isinstance(target, ast.Name):
            self.check_assignable(target.id, target)
            s = s.effect(target.id, v.text)
            if bind:
                s = s.bind(target.id, v)
            return [s]
        if isinstance(target, (ast.Tuple, ast.List)):
            states = [s]
            for i, elt in enumerate(target.elts):
                if isinstance(elt, ast.Starred):
                    self.error("SyntaxError: starred assignment is not supported by pytla.", elt)
                ev = V(f"{p(v.text)}[{i + 1}]", v.type.at(i))
                new = []
                for x in states:
                    new.extend(self.store(elt, ev, x, True) if not x.exc else [x])
                states = new
            return states
        if isinstance(target, ast.Subscript):
            return update_lvalue(self.tr, target, lambda old, st: [(st, v.text)], s, compose=True)
        if isinstance(target, ast.Starred):
            self.error("SyntaxError: starred assignment is not supported by pytla.", target)
        if isinstance(target, ast.Attribute):
            self.error("AttributeError: attribute assignment is not supported by pytla.", target)
        self.error("SyntaxError: this assignment target is not supported by pytla.", target)

    def assign_states(self, targets: list, value: ast.AST, s: S) -> list[S]:
        out: list[S] = []
        if (len(targets) == 1 and isinstance(targets[0], (ast.Tuple, ast.List))
                and isinstance(value, (ast.Tuple, ast.List))
                and len(targets[0].elts) == len(value.elts)
                and not any(isinstance(e, ast.Starred) for e in value.elts)):
            for s1, vs in self.tr.seq(value.elts, s):
                if s1.exc:
                    out.append(s1)
                    continue
                states = [s1]
                for elt, ev, vnode in zip(targets[0].elts, vs, value.elts):
                    self._alias_warning(vnode, elt)
                    new = []
                    for x in states:
                        new.extend(self.store(elt, ev, x, True) if not x.exc else [x])
                    states = new
                out.extend(states)
            return out
        for s1, v in self.tr.ev(value, s):
            if s1.exc:
                out.append(s1)
                continue
            states = [s1]
            for target in targets:
                self._alias_warning(value, target)
                new = []
                for x in states:
                    new.extend(self.store(target, v, x, False) if not x.exc else [x])
                states = new
            out.extend(states)
        return out

    def st_Assign(self, st, nxt):
        self._check_chain(st)
        self.simple(st, self.assign_states(st.targets, st.value, S()), nxt)

    def st_AnnAssign(self, st, nxt):
        if st.value is None:
            self.simple(st, [S()], nxt)
            return
        self.simple(st, self.assign_states([st.target], st.value, S()), nxt)

    def st_AugAssign(self, st, nxt):
        target = st.target
        if isinstance(target, ast.Name):
            load = ast.copy_location(ast.Name(id=target.id, ctx=ast.Load()), target)
        elif isinstance(target, ast.Subscript):
            load = ast.copy_location(ast.Subscript(value=target.value, slice=target.slice,
                                                   ctx=ast.Load()), target)
        else:
            self.error("SyntaxError: this assignment target is not supported by pytla.", target)
        binop = ast.copy_location(ast.BinOp(left=load, op=st.op, right=st.value), st)
        self.simple(st, self.assign_states([target], binop, S()), nxt)

    def st_Delete(self, st, nxt):
        states = [S()]
        for target in st.targets:
            if isinstance(target, ast.Name):
                self.error(DEL_VAR_ERROR, st)
            if not isinstance(target, ast.Subscript) or isinstance(target.slice, ast.Slice):
                self.error("SyntaxError: this 'del' target is not supported by pytla; only "
                           "'del x[i]' and 'del d[k]' are.", st)
            new = []
            for s in states:
                if s.exc:
                    new.append(s)
                    continue
                new.extend(self._delete(target, s))
            states = new
        self.simple(st, states, nxt)

    def _delete(self, target: ast.Subscript, s: S) -> list[S]:
        base_t = self.types.of(target.value)
        out = []
        for s1, iv in self.tr.ev(target.slice, s):
            if s1.exc:
                out.append(s1)
                continue

            def fn(old, st, iv=iv):
                if base_t.kind == "dict":
                    self.lib.use("Remove")
                    fail = f"{p(iv.text)} \\notin DOMAIN {p(old)}"
                    res = []
                    for x in self.tr.may_fail(st, "KeyError", fail):
                        if x.exc:
                            res.append((x, None))
                            continue
                        if not self.catches("KeyError"):
                            x = x.cond(f'Assert({neg(fail)}, "KeyError")')
                        res.append((x, f"Remove({old}, {iv.text})"))
                    return res
                if base_t.kind != "list":
                    self.error(f"TypeError: '{base_t}' object doesn't support item deletion", target)
                idx = p(self.tr.index_text(old, iv, target.slice))
                fail = self.tr.out_of_range(old, iv, target.slice)
                res = []
                for x in self.tr.may_fail(st, "IndexError", fail):
                    if x.exc:
                        res.append((x, None))
                        continue
                    if not self.catches("IndexError"):
                        x = x.cond(f'Assert({neg(fail)}, "IndexError: list assignment index out of range")')
                    res.append((x, f"SubSeq({old}, 1, {idx} - 1) \\o SubSeq({old}, {idx} + 1, Len({old}))"))
                return res
            out.extend(update_lvalue(self.tr, target.value, fn, s1))
        return out

    def st_Return(self, st, nxt):
        target = self.route("return", self.num.returns[id(st)])
        states = self.states_of(self.tr.ev(st.value, S())) if st.value is not None else [S()]
        self.simple(st, states, target)

    def st_Break(self, st, nxt):
        self.simple(st, [S()], self.route("break"))

    def st_Continue(self, st, nxt):
        self.simple(st, [S()], self.route("continue"))

    def _exception_name(self, st) -> tuple[str, str]:
        exc = st.exc
        if exc is None:
            for frame in reversed(self.frames):
                if isinstance(frame, HandlerFrame):
                    return frame.exc, frame.exc
            self.error("RuntimeError: No active exception to reraise", st)
        call_args = []
        if isinstance(exc, ast.Call):
            call_args = exc.args
            exc = exc.func
        if not isinstance(exc, ast.Name) or exception_class(exc.id) is None:
            self.error("SyntaxError: only built-in exceptions can be raised by pytla.", st)
        message = exc.id
        if call_args and isinstance(call_args[0], ast.Constant):
            message += f": {call_args[0].value}"
        return exc.id, message

    def st_Raise(self, st, nxt):
        name, message = self._exception_name(st)
        target = self.route("exc", name)
        n = self.num.of(st)
        if target is not None:
            self.simple(st, [S()], target)
            return
        self.checks.append(CheckDef(f"RaiseLine{n}", message, "FALSE", [n]))

    def st_Assert(self, st, nxt):
        n = self.num.of(st)
        self.no_catch = True
        try:
            paths = self.tr.cond(st.test, S())
        finally:
            self.no_catch = False
        if len(paths) != 1 or paths[0][0].effects:
            self.error(ASSERT_MUTATION, st)
        message = "AssertionError"
        if isinstance(st.msg, ast.Constant):
            message += f": {st.msg.value}"
        self.checks.append(CheckDef(f"AssertLine{n}", message, paths[0][1].text, [n]))
        self.simple(st, [S()], nxt)

    def st_FunctionDef(self, st, nxt):
        pass

    def st_AsyncFunctionDef(self, st, nxt):
        self.error(GENERATOR_ERROR, st)

    st_AsyncFor = st_AsyncWith = st_AsyncFunctionDef

    def st_With(self, st, nxt):
        self.error(FILE_ERROR, st)

    def st_ClassDef(self, st, nxt):
        self.error(CLASS_ERROR, st)

    def st_Import(self, st, nxt):
        self.error(IMPORT_ERROR, st)

    st_ImportFrom = st_Import

    # ------------------------------------------------------------------ decisions
    def decide(self, line: LineDef, branches, else_label: str, else_target: Target):
        """branches: (label, condition node, target); the first true branch is taken."""
        states = [S()]
        for label, node, target in branches:
            fall = []
            for s in states:
                for s1, v in self.tr.cond(node, s):
                    if s1.exc:
                        line.add("", s1, self.exc_target(s1.exc))
                        continue
                    line.add(label, s1.cond(v.text), target)
                    rest = s1.cond(neg(v.text))
                    if rest is not None:
                        fall.append(rest)
            states = fall
        for s in states:
            line.add(else_label, s, else_target)

    def st_If(self, st, nxt):
        line = LineDef(self.num.of(st), self.comment(st))
        branches = []
        node = st
        index = 0
        while True:
            label = "If" if index == 0 else f"If{index}"
            branches.append((label, node.test, self.entry_of(node.body, nxt)))
            self.block(node.body, nxt)
            if is_elif(self.source, node):
                node = node.orelse[0]
                index += 1
                continue
            else_target = self.entry_of(node.orelse, nxt) if node.orelse else nxt
            if node.orelse:
                self.block(node.orelse, nxt)
            break
        self.decide(line, branches, "Else", else_target)
        self.lines.append(line)

    def st_While(self, st, nxt):
        n = self.num.of(st)
        line = LineDef(n, self.comment(st))
        here = Target(n)
        self.frames.append(LoopFrame(here, nxt))
        self.block(st.body, here)
        self.frames.pop()
        false_target = self.entry_of(st.orelse, nxt) if st.orelse else nxt
        if st.orelse:
            self.block(st.orelse, nxt)
        self.decide(line, [("True", st.test, self.entry_of(st.body, here))], "False", false_target)
        self.lines.append(line)

    # ------------------------------------------------------------------ for loops
    def _range_args(self, st: ast.For):
        it = st.iter
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id in ("enumerate", "zip"):
            self.error(ITER_ERROR.format(name=it.func.id), it)
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                and self.var_kind("range") == "builtin"):
            self.error(FOR_ERROR, st)
        if not isinstance(st.target, ast.Name):
            self.error(FOR_ERROR, st)
        if it.keywords or not 1 <= len(it.args) <= 3:
            self.error("TypeError: range expected 1 to 3 integer arguments", it)
        args = list(it.args)
        if len(args) == 1:
            start, stop, step = None, args[0], None
        elif len(args) == 2:
            start, stop, step = args[0], args[1], None
        else:
            start, stop, step = args
        if step is not None and literal_int(step) == 0:
            self.error(RANGE_ZERO, it)
        return start, stop, step

    def _pure(self, node, what="range() arguments") -> str:
        return self.tr.pure(node, S(), what).text

    def for_entry(self, st: ast.For) -> Target:
        start, stop, step = self._range_args(st)
        var = st.target.id

        def extras(effects: dict[str, str]):
            saved = self.subst
            self.subst = dict(effects)
            try:
                a = literal_int(start) if start is not None else 0
                k = literal_int(step) if step is not None else 1
                if a is not None and k is not None:
                    text = str(a - k)
                else:
                    a_text = self._pure(start) if start is not None else "0"
                    k_text = self._pure(step) if step is not None else "1"
                    text = f"{p(a_text)} - {p(k_text)}"
            finally:
                self.subst = saved
            return [(var, text)]
        return Target(self.num.of(st), extras=extras)

    def st_For(self, st, nxt):
        start, stop, step = self._range_args(st)
        var = st.target.id
        self.check_assignable(var, st.target)
        n = self.num.of(st)
        here = Target(n)
        i_text = self.var_text(var)
        stop_text = self._pure(stop)
        step_lit = literal_int(step) if step is not None else 1
        step_text = self._pure(step) if step is not None else "1"
        nxt_val = f"{p(i_text)} + {p(step_text)}"
        if step_lit is None:
            guard = (f"IF {p(step_text)} > 0 THEN {nxt_val} < {p(stop_text)} "
                     f"ELSE {nxt_val} > {p(stop_text)}")
        elif step_lit > 0:
            guard = f"{nxt_val} < {p(stop_text)}"
        else:
            guard = f"{nxt_val} > {p(stop_text)}"
        base = S()
        if step_lit is None:
            base = base.cond(f'Assert({p(step_text)} # 0, "{RANGE_ZERO}")')
        self.frames.append(LoopFrame(here, nxt))
        self.block(st.body, here)
        self.frames.pop()
        false_target = self.entry_of(st.orelse, nxt) if st.orelse else nxt
        if st.orelse:
            self.block(st.orelse, nxt)
        line = LineDef(n, self.comment(st))
        line.add("True", base.cond(guard).effect(var, nxt_val), self.entry_of(st.body, here))
        line.add("False", base.cond(neg(guard)), false_target)
        self.lines.append(line)

    # ------------------------------------------------------------------ try
    def _handler_classes(self, h: ast.ExceptHandler):
        if h.name:
            self.error("SyntaxError: 'except ... as name' is not supported by pytla; use "
                       "'except ...:' instead.", h)
        if h.type is None:
            return None, "Exception"
        nodes = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
        classes = []
        for n in nodes:
            cls = exception_class(n.id) if isinstance(n, ast.Name) else None
            if cls is None:
                self.error("SyntaxError: only built-in exceptions can be caught by pytla.", h)
            classes.append(cls)
        return classes, nodes[0].id

    def st_Try(self, st, nxt):
        if type(st).__name__ == "TryStar":
            self.error("SyntaxError: 'except*' is not supported by pytla.", st)
        fin = None
        if st.finalbody:
            number = self.num.headers[(id(st), "finally")]
            fin = FinallyFrame(number, self.entry_of(st.finalbody, nxt), f"finally{number}")
            self.finally_frames.append(fin)
            self.frames.append(fin)
        after = fin.exit(nxt) if fin else nxt
        handlers = []
        for h in st.handlers:
            classes, _ = self._handler_classes(h)
            handlers.append((classes, self.entry_of(h.body, after)))
        body_next = self.entry_of(st.orelse, after) if st.orelse else after
        self.frames.append(TryFrame(handlers))
        self.block(st.body, body_next)
        self.frames.pop()
        for h in st.handlers:
            _, exc_name = self._handler_classes(h)
            self.frames.append(HandlerFrame(exc_name))
            self.block(h.body, after)
            self.frames.pop()
        if st.orelse:
            self.block(st.orelse, after)
        if fin:
            self.frames.pop()
            self.block(st.finalbody, Target(dispatch=fin))

    # ------------------------------------------------------------------ match
    def _pattern(self, pat, subject: V, s: S) -> tuple[str, S] | None:
        """(condition, state with captures) for a pattern; None for a wildcard."""
        if isinstance(pat, ast.MatchValue):
            v = self.tr.pure(pat.value, s, "a case pattern")
            return f"{p(subject.text)} = {p(v.text)}", s
        if isinstance(pat, ast.MatchSingleton):
            text = {True: "TRUE", False: "FALSE", None: "PyNone"}[pat.value]
            if pat.value is None:
                self.uses_none = True
            return f"{p(subject.text)} = {text}", s
        if isinstance(pat, ast.MatchOr):
            parts = []
            for alt in pat.patterns:
                r = self._pattern(alt, subject, s)
                if r is None:
                    return "TRUE", s
                if r[1].effects != s.effects:
                    self.error("SyntaxError: capture patterns inside '|' are not supported by pytla.", pat)
                parts.append(p(r[0]))
            return " \\/ ".join(parts), s
        if isinstance(pat, ast.MatchAs):
            if pat.pattern is None:
                if pat.name is None:
                    return None
                self.check_assignable(pat.name, pat)
                return "TRUE", s.effect(pat.name, subject.text).bind(pat.name, subject)
            r = self._pattern(pat.pattern, subject, s)
            cond, s2 = r if r is not None else ("TRUE", s)
            if pat.name:
                s2 = s2.effect(pat.name, subject.text).bind(pat.name, subject)
            return cond, s2
        self.error(MATCH_ERROR, pat)

    def st_Match(self, st, nxt):
        n = self.num.of(st)
        line = LineDef(n, self.comment(st))
        for case in st.cases:
            self.block(case.body, nxt)
        for s0, subject in self.tr.ev(st.subject, S()):
            if s0.exc:
                line.add("", s0, self.exc_target(s0.exc))
                continue
            states = [s0]
            index = 0
            for case in st.cases:
                target = self.entry_of(case.body, nxt)
                r = self._pattern(case.pattern, subject, S(bindings=s0.bindings))
                wildcard = r is None and case.guard is None
                if wildcard:
                    for s in states:
                        line.add("Else", s, target)
                    states = []
                    break
                index += 1
                cond, cap = r if r is not None else ("TRUE", S())
                guard_paths = [(cap, None)]
                if case.guard is not None:
                    guard_paths = self.tr.cond(case.guard, cap)
                    if len(guard_paths) != 1 or guard_paths[0][0].effects != cap.effects:
                        self.error("SyntaxError: mutation inside a case guard is not supported by pytla.", case.guard)
                full = cond if case.guard is None else conj([cond, guard_paths[0][1].text])
                fall = []
                for s in states:
                    taken = s.cond(full)
                    if taken is not None:
                        for k, v in cap.effects:
                            taken = taken.effect(k, v)
                        line.add(f"Case{index}", taken, target)
                    rest = s.cond(neg(full))
                    if rest is not None:
                        fall.append(rest)
                states = fall
            for s in states:
                line.add("Else", s, nxt)
        self.lines.append(line)

    # ------------------------------------------------------------------ checks
    def _user_checks(self):
        for i, check in enumerate(self.spec.py_checks, 1):
            try:
                tree = ast.parse(check.condition, mode="eval")
            except SyntaxError as e:
                raise TranslationError(f"SyntaxError: py_checks entry {check.condition!r} of "
                                       f"{self.name} is not valid Python: {e.msg}") from None
            self.no_catch = True
            try:
                paths = self.tr.cond(tree.body, S())
            except TranslationError as e:
                raise TranslationError(f"{e.message} (in py_checks entry {check.condition!r} "
                                       f"of {self.name})") from None
            finally:
                self.no_catch = False
            if len(paths) != 1 or paths[0][0].effects:
                raise TranslationError(f"SyntaxError: py_checks entry {check.condition!r} of "
                                       f"{self.name} may not mutate anything.")
            self.checks.append(CheckDef(f"PyCheck{i}", None, paths[0][1].text, check.lines))
        for i, check in enumerate(self.spec.tla_checks, 1):
            self.checks.append(CheckDef(f"TlaCheck{i}", None, check.condition, check.lines))

    # ------------------------------------------------------------------ rendering
    def finally_vars(self) -> list[str]:
        return [f.var for f in self.finally_frames if len(f.exits) > 1]

    def expand(self, t: Target):
        """[(guards, pc, extras functions, sets)] for a jump to t."""
        if t.dispatch is not None:
            fin = t.dispatch
            if len(fin.exits) == 1:
                return self.expand(fin.exits[0])
            out = []
            for code, ex in enumerate(fin.exits, 1):
                for g, pc, extras, sets in self.expand(ex):
                    out.append(([f"{self.var_text(fin.var)} = {code}"] + g, pc, extras, sets))
            return out
        sets = [(f, c) for f, c in t.sets if len(f.exits) > 1]
        return [([], t.pc, [t.extras] if t.extras else [], sets)]

    def pc_text(self) -> str:
        return "pc[self]" if self.proc else "pc"

    def render_updates(self, effects: dict[str, str], pc_value: int) -> tuple[list[str], set[str]]:
        lines = []
        changed = set()
        for var, value in effects.items():
            tname = self.names[var]
            changed.add(tname)
            if self.proc and self.var_kind(var) in ("param", "local"):
                lines.append(f"{tname}' = [{tname} EXCEPT ![self] = {value}]")
            else:
                lines.append(f"{tname}' = {value}")
        if self.proc:
            lines.append(f"pc' = [pc EXCEPT ![self] = {pc_value}]")
        else:
            lines.append(f"pc' = {pc_value}")
        return lines, changed

    def line_name(self, n: int) -> str:
        return f"{self.prefix}Line{n}"

    def render_lines(self, all_vars: list[str]) -> tuple[list[str], list[str], list[tuple[int, set, set]]]:
        """(definition blocks, top-level line names, race info per line)."""
        from .layout import conj_list
        blocks, tops, races = [], [], []
        param = "(self)" if self.proc else ""
        for line in sorted(self.lines, key=lambda ln: ln.number):
            entries = []
            keys = []
            for a in line.actions:
                if not a.state.exc and a.state.key not in keys:
                    keys.append(a.state.key)
            exc_count = 0
            has_exc = any(a.state.exc for a in line.actions)
            for a in line.actions:
                if a.state.exc:
                    exc_count += 1
                    tag = f"Except{exc_count}"
                else:
                    tag = f"Cond{keys.index(a.state.key) + 1}" if len(keys) > 1 else ""
                    if has_exc and not a.label and not tag:
                        tag = "Normal"
                expansions = self.expand(a.target)
                for k, (guards, pc, extras, sets) in enumerate(expansions, 1):
                    suffix = a.label + tag + (f"Exit{k}" if len(expansions) > 1 else "")
                    effects = dict(a.state.effects)
                    for fin, code in sets:
                        effects[fin.var] = str(code)
                    for fn in extras:
                        for var, text in fn(effects):
                            effects[var] = text
                    conds = [f"{self.pc_text()} = {line.number}"] + list(a.state.conds) + guards
                    updates, changed = self.render_updates(effects, pc)
                    unchanged = [v for v in all_vars if v not in changed and v != "pc"]
                    body = conds + updates
                    if unchanged:
                        body.append("UNCHANGED " + (unchanged[0] if len(unchanged) == 1
                                                    else "<<" + ", ".join(unchanged) + ">>"))
                    entries.append((suffix, conj_list(body)))
                    reads = {v for v in a.state.reads if v in self.shared}
                    writes = {v for v in effects if v in self.shared}
                    races.append((line.number, reads, writes))
            names_seen: dict[str, int] = {}
            fixed = []
            for suffix, body in entries:
                if suffix in names_seen:
                    names_seen[suffix] += 1
                    suffix = f"{suffix}{names_seen[suffix]}"
                else:
                    names_seen[suffix] = 1
                fixed.append((suffix, body))
            base = self.line_name(line.number)
            header = f"\\* {line.number}: {line.comment}"
            if len(fixed) == 1 and fixed[0][0] == "":
                blocks.append(f"{header}\n{base}{param} ==\n{_indent(fixed[0][1], 4)}")
            else:
                parts = []
                for suffix, body in fixed:
                    parts.append(f"{base}{suffix}{param} ==\n{_indent(body, 4)}")
                arms = [f"{base}{suffix}{param}" for suffix, _ in fixed]
                parts.append(f"{base}{param} == " + " \\/ ".join(arms))
                blocks.append(header + "\n" + "\n\n".join(parts))
            if line.actions:
                tops.append(base)
        return blocks, tops, races

    def init_parts(self) -> dict:
        """What Init needs: entry pc and the loop-index initialisation, if any."""
        expansions = self.expand(self.entry)
        guards, pc, extras, sets = expansions[0]
        init_extra = []
        for fn in extras:
            init_extra.extend(fn({}))
        return {"pc": pc, "extras": init_extra}

    def check_texts(self) -> list[CheckDef]:
        out = []
        for c in self.checks:
            text = c.text
            if c.lines is not None:
                lines = c.lines
                pc = self.pc_text()
                where = f"{pc} = {lines[0]}" if len(lines) == 1 else \
                    f"{pc} \\in {{{', '.join(str(x) for x in lines)}}}"
                text = f"{where} => {p(text)}"
            out.append(CheckDef(c.name, c.comment, text, c.lines))
        return out


def _indent(text: str, n: int) -> str:
    pad = " " * n
    return "\n".join(pad + line for line in text.split("\n"))
