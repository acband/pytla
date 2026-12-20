"""Translating a Python file: one .tla and .cfg per tagged function (or process group)."""
from __future__ import annotations

import ast
import copy
import inspect
import itertools
import os
from dataclasses import dataclass, field
from types import ModuleType

from .analysis import SEMICOLON_ERROR, analyse_scope, find_semicolon, number_function
from .domains import Definitions
from .errors import PytlaError, TranslationError
from .frontend import TaggedFunction, discover, nested_tagged
from .helpers import STATIC, Library
from .module import ModuleText, concurrent_module, single_module
from .naming import GENERATED, Fresh, tla_name
from .statements import FunctionTranslator, HelperInfo, ModuleState
from .types import type_of_value, unify
from .values import chars_of_value, python_to_tla

NO_CHECKS_WARNING = "no invariant listed; consider adding some in py_checks or tla_checks."
NESTED_SCOPE_ERROR = ("NameError: a nested function may not access variables outside of its "
                      "scope; pass them in as parameters instead.")
RECURSION_ERROR = "RecursionError: recursive calls are not supported by pytla."
PID_WARNING = ("no 'pid' parameter found in {function}; name a parameter 'pid' to receive the "
               "process number (0, 1, ...).")


@dataclass
class SpecResult:
    name: str
    functions: list[str]
    tla_path: str | None = None
    cfg_path: str | None = None
    warnings: list[str] = field(default_factory=list)
    initial_states: int = 0
    listing: list[tuple[str, list[tuple[int, str]]]] = field(default_factory=list)
    depends: list[str] = field(default_factory=list)
    invariants: list[str] = field(default_factory=list)
    properties: list[str] = field(default_factory=list)
    error: PytlaError | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def default_out_dir(path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(path)), "tla")


class FileTranslator:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.module, top = discover(self.path)
        self.functions: dict[str, TaggedFunction] = {}
        for t in top:
            if t.name in self.functions:
                raise PytlaError(f"NameError: more than one @tla function is named '{t.name}'.")
            self.functions[t.name] = t
        for t in list(top):
            for inner in nested_tagged(t, self.module):
                if inner.name in self.functions:
                    raise PytlaError(f"NameError: more than one @tla function is named '{inner.name}'.")
                self.functions[inner.name] = inner
        self.scopes = {name: analyse_scope(t.node) for name, t in self.functions.items()}
        self.tables: dict[str, tuple[HelperInfo, list[str]]] = {}
        self.module_names: dict[str, str] = {}

    # ------------------------------------------------------------------ helpers
    def error(self, message: str, t: TaggedFunction, node=None):
        raise TranslationError(message, node or t.node, t.source)

    def callees(self, t: TaggedFunction) -> list[tuple[str, ast.Call]]:
        out = []
        scope = self.scopes[t.name]
        calls = list(scope.calls)
        for check in t.spec.py_checks:
            try:
                tree = ast.parse(check.condition, mode="eval")
            except SyntaxError:
                continue
            calls += [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        for call in calls:
            if isinstance(call.func, ast.Name) and call.func.id in self.functions:
                callee = self.functions[call.func.id]
                if callee.parent is None or callee.parent == t.name:
                    out.append((call.func.id, call))
        return out

    def recursion_errors(self) -> dict[str, TranslationError]:
        """Functions that take part in a call cycle, with the error pointing at the call."""
        errors: dict[str, TranslationError] = {}
        state: dict[str, int] = {}

        def visit(name, stack):
            state[name] = 1
            for callee, call in self.callees(self.functions[name]):
                if state.get(callee) == 1:
                    t = self.functions[name]
                    err = TranslationError(RECURSION_ERROR, call, t.source)
                    for member in stack[stack.index(callee):]:
                        errors.setdefault(member, err)
                elif callee not in state:
                    visit(callee, stack + [callee])
            state[name] = 2
        for name in self.functions:
            if name not in state:
                visit(name, [name])
        return errors

    def global_kinds(self, names: list[str]) -> tuple[dict, dict]:
        """(shared variables, constants) among module-level names used by `names`."""
        mod = vars(self.module)
        shared, consts = {}, {}
        for fname in names:
            scope = self.scopes[fname]
            local = set(scope.params) | set(scope.locals) | set(scope.nested)
            written = (scope.declared_global & set(scope.assigned)) | (scope.mutated - local)
            for g in sorted(written):
                if g in mod and not callable(mod[g]):
                    shared[g] = copy.deepcopy(mod[g])
        for fname in names:
            scope = self.scopes[fname]
            local = set(scope.params) | set(scope.locals) | set(scope.nested)
            for g in sorted(scope.reads - local):
                if g in shared or g not in mod:
                    continue
                value = mod[g]
                if callable(value) or isinstance(value, ModuleType):
                    continue
                consts[g] = value
        return shared, consts

    def written_globals_anywhere(self) -> set[str]:
        out = set()
        for fname in self.functions:
            shared, _ = self.global_kinds([fname])
            out |= set(shared)
        return out

    def check_helper(self, t: TaggedFunction):
        """A called function must not depend on state outside its arguments."""
        scope = self.scopes[t.name]
        shared, consts = self.global_kinds([t.name])
        if shared or set(consts) & self.written_globals_anywhere():
            self.error(NESTED_SCOPE_ERROR, t)
        if t.parent is not None:
            outer = self.scopes[t.parent]
            outer_vars = set(outer.params) | set(outer.locals)
            own = set(scope.params) | set(scope.locals)
            if (scope.reads - own) & outer_vars:
                self.error(NESTED_SCOPE_ERROR, t)

    def build_table(self, t: TaggedFunction) -> tuple[HelperInfo, list[str]]:
        if t.name in self.tables:
            return self.tables[t.name]
        self.check_helper(t)
        spec = t.spec
        params = list(spec.domains)
        pools = [list(d.values()) for d in spec.domains.values()]
        results = []
        mutated: set[int] = set()
        for combo in itertools.product(*pools):
            args = copy.deepcopy(list(combo))
            try:
                result = t.func(*args)
            except Exception:
                continue
            for i, (before, after) in enumerate(zip(combo, args)):
                if before != after:
                    mutated.add(i)
            results.append((combo, result, args))
        mutated_list = sorted(mutated)
        table = f"{tla_name(t.name)}Table"
        defs = Definitions()
        sets = [spec.domains[p].define(f"{tla_name(t.name)}_{tla_name(p)}", defs) for p in params]
        lines = [f"{n} == {d}" for n, d in defs.lines]
        bound = [f"{tla_name(p)}" for p in params]
        args_valid = f"{tla_name(t.name)}ArgsValid"
        if params:
            gens = ", ".join(f"{b} \\in {s}" for b, s in zip(bound, sets))
            lines.append(f"{args_valid} == {{<<{', '.join(bound)}>> : {gens}}}")
        else:
            lines.append(f"{args_valid} == {{<< >>}}")
        arms = []
        for combo, result, after in results:
            key = "<<" + ", ".join(python_to_tla(v) for v in combo) + ">>"
            value = python_to_tla(result)
            if mutated_list:
                value = "<<" + ", ".join([value] + [python_to_tla(after[i]) for i in mutated_list]) + ">>"
            arms.append((key, value))
        total = 1
        for pool in pools:
            total *= len(pool)
        domain = args_valid
        if len(results) < total:
            ok_keys = ", ".join(k for k, _ in arms)
            domain = f"{{{ok_keys}}}"
        if not arms:
            body = f"{table} == << >>"
        elif len(arms) == 1:
            body = f"{table} == [a \\in {domain} |-> {arms[0][1]}]"
        else:
            body = (f"{table} == [a \\in {domain} |->\n    CASE "
                    + "\n      [] ".join(f"a = {k} -> {v}" for k, v in arms) + "]")
        lines.append(body)
        result_type = unify([type_of_value(r) for _, r, _ in results])
        defaults = {}
        for p_ in inspect.signature(t.func).parameters.values():
            if p_.default is not p_.empty:
                defaults[p_.name] = p_.default
        info = HelperInfo(table, params, defaults, mutated_list, result_type)
        self.tables[t.name] = (info, lines)
        return info, lines

    def helper_closure(self, names: list[str]) -> list[str]:
        """Every function called (directly or not) by `names`, callees first."""
        order: list[str] = []
        visiting: set[str] = set()

        def visit(name):
            visiting.add(name)
            for callee, _ in self.callees(self.functions[name]):
                if callee not in order and callee not in visiting:
                    visit(callee)
                    order.append(callee)
        for n in names:
            visit(n)
        return order

    # ------------------------------------------------------------------ specs
    def groups(self) -> list[tuple[str, list[str]]]:
        """(module name, process list) for each spec, in file order."""
        specs = []
        grouped: set[str] = set()
        for name, t in self.functions.items():
            if t.spec.mutex is None or name in grouped:
                continue
            members = [name] + list(t.spec.mutex.others)
            for m in members:
                if m not in self.functions:
                    self.error(f"NameError: mutual exclusion check on {name} lists '{m}', which is "
                               f"not a @tla function in this file.", t)
            distinct = sorted(set(members), key=lambda n: list(self.functions).index(n))
            expected = sorted(members)
            for m in distinct:
                other = self.functions[m]
                if other.spec.mutex is None or sorted([m] + other.spec.mutex.others) != expected:
                    self.error(f"ValueError: mutual exclusion check on {name} lists {m}, but {m} "
                               f"has no matching entry; every listed function must list the "
                               f"others.", t)
            procs = sorted(members, key=lambda n: list(self.functions).index(n))
            grouped |= set(distinct)
            specs.append(("_".join(tla_name(p) for p in procs), procs))
        for name, t in self.functions.items():
            if name not in grouped:
                specs.append((tla_name(name), [name]))
        order = list(self.functions)
        specs.sort(key=lambda spec: order.index(spec[1][0]))
        return specs

    def _names(self, translators, shared, consts) -> dict[str, str]:
        names = {}
        for t in translators:
            for n in t.params + t.locals:
                names[n] = tla_name(n)
        for g in list(shared) + list(consts):
            names[g] = tla_name(g)
        seen = {}
        for py, tl in names.items():
            if tl in seen and seen[tl] != py:
                raise PytlaError(f"NameError: '{py}' and '{seen[tl]}' would both be called "
                                 f"'{tl}' in TLA+; rename one of them.")
            seen[tl] = py
        return names

    def translate_spec(self, module_name: str, procs: list[str]) -> tuple[ModuleText, list[str]]:
        distinct = list(dict.fromkeys(procs))
        for fname in distinct:
            t = self.functions[fname]
            line = find_semicolon(t.source)
            if line is not None:
                raise TranslationError(SEMICOLON_ERROR, ast.Pass(lineno=line, col_offset=0), t.source)
        helper_names = self.helper_closure(distinct)
        helpers, table_lines = {}, []
        for h in helper_names:
            info, lines = self.build_table(self.functions[h])
            helpers[h] = info
            table_lines += lines
        shared, consts = self.global_kinds(distinct)
        warnings: list[str] = []
        lib = Library()
        taken = set(GENERATED) | set(STATIC) | {"PyOrd", "PyChr", "Procs", "CriticalLines"}
        fresh = Fresh(taken)
        state = ModuleState(lib, fresh, warnings)
        concurrent = self.functions[distinct[0]].spec.mutex is not None
        prefixed = concurrent and len(distinct) > 1
        names: dict[str, str] = {}
        translators: dict[str, FunctionTranslator] = {}
        for fname in distinct:
            t = self.functions[fname]
            translators[fname] = FunctionTranslator(
                name=fname, node=t.node, source=t.source, spec=t.spec,
                module_globals=vars(self.module), module=state, helpers=helpers,
                tagged_names=set(self.functions), shared=set(shared), consts=set(consts),
                proc=concurrent, prefix=f"{tla_name(fname)}_" if prefixed else "", names=names)
        names.update(self._names(translators.values(), shared, consts))
        taken |= set(names.values())
        taken |= {line.split(" ==")[0] for line in table_lines}
        for t in translators.values():
            for d in t.spec.domains.values():
                lib.chars |= d.chars()
            for v in list(shared.values()) + list(consts.values()):
                chars_of_value(v, lib.chars)
        for t in translators.values():
            t.translate()
            for f in t.finally_vars():
                names[f] = f
        for fname, t in translators.items():
            spec = t.spec
            has_assert = any(c.name.startswith(("AssertLine", "RaiseLine")) for c in t.checks)
            if not (spec.py_checks or spec.tla_checks or spec.termination or spec.mutex or has_assert):
                state.warn(NO_CHECKS_WARNING)
        if concurrent:
            if not any("pid" in t.params for t in translators.values()):
                for fname in distinct:
                    state.warn(PID_WARNING.format(function=fname))
            mutex = {f: self.functions[f].spec.mutex.critical for f in distinct}
            text = concurrent_module(module_name, procs, translators, shared, consts,
                                     table_lines, mutex, prefixed)
        else:
            text = single_module(module_name, translators[distinct[0]], shared, consts,
                                 table_lines)
        return text, warnings

    def run(self, out_dir: str | None = None, only: list[str] | None = None) -> list[SpecResult]:
        out_dir = out_dir or default_out_dir(self.path)
        recursion = self.recursion_errors()
        results = []
        for module_name, procs in self._ordered(self.groups()):
            if only and not set(procs) & set(only):
                continue
            distinct = list(dict.fromkeys(procs))
            res = SpecResult(module_name, distinct)
            res.listing = []
            try:
                for fname in distinct + self.helper_closure(distinct):
                    if fname in recursion:
                        raise recursion[fname]
                text, warnings = self.translate_spec(module_name, procs)
                for fname in distinct:
                    t = self.functions[fname]
                    res.listing.append((fname, number_function(t.node, t.source).listing))
                os.makedirs(out_dir, exist_ok=True)
                res.tla_path = os.path.join(out_dir, f"{module_name}.tla")
                res.cfg_path = os.path.join(out_dir, f"{module_name}.cfg")
                with open(res.tla_path, "w") as f:
                    f.write(text.tla)
                with open(res.cfg_path, "w") as f:
                    f.write(text.cfg)
                res.warnings = warnings
                res.initial_states = text.initial_states
                res.invariants = text.invariants
                res.properties = text.properties
                res.depends = [tla_name(h) for h in self.helper_closure(distinct)]
            except PytlaError as e:
                res.error = e
            results.append(res)
        return results


    def _ordered(self, groups):
        """Specs of called functions before the specs that call them."""
        done: list[tuple[str, list[str]]] = []
        pending = list(groups)
        while pending:
            for g in pending:
                needs = set(self.helper_closure(list(dict.fromkeys(g[1]))))
                provided = {f for _, procs in done for f in procs}
                if needs <= provided | (needs - {f for _, ps in pending for f in ps}):
                    done.append(g)
                    pending.remove(g)
                    break
            else:
                done += pending
                break
        return done


def translate_file(path: str, out_dir: str | None = None, only: list[str] | None = None) -> list[SpecResult]:
    """Translate every @tla function in `path`; returns one result per spec written."""
    return FileTranslator(path).run(out_dir, only)


def line_listing(path: str) -> list[tuple[str, list[tuple[int, str]]]]:
    """The generated line numbering of every @tla function in `path`."""
    ft = FileTranslator(path)
    return [(name, number_function(t.node, t.source).listing) for name, t in ft.functions.items()]
