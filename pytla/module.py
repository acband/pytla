"""Assembling the TLA+ module and TLC configuration for one spec."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .domains import Definitions
from .layout import conj_list, disj_list
from .statements import CheckDef, FunctionTranslator
from .types import default_tla
from .values import python_to_tla

RACE_WARNING = ("{lines} read and write shared variables in one step; real Python threads "
                "may interleave inside {them}.")
EXCESSIVE_WARNING = "excessive initial states detected; consider stricter ranges on parameters."
UPPER_BOUND_NOTE = "the count is taken before filters are applied, so it is an upper bound."
MAX_INITIAL_STATES = 100_000


@dataclass
class ModuleText:
    name: str
    tla: str
    cfg: str
    initial_states: int
    invariants: list[str] = field(default_factory=list)
    properties: list[str] = field(default_factory=list)


def _finish(text: str, module) -> str:
    body = text.split("\n", 2)
    if re.search(r"\bPyNone\b", body[2]):
        module.uses_none = True
        text = "\n".join(body[:2] + ["CONSTANT PyNone", body[2]])
    return _fix_brackets(text)


def _fix_brackets(text: str) -> str:
    while ">>>>" in text:
        text = text.replace(">>>>", ">> >>")
    while "<<<<" in text:
        text = text.replace("<<<<", "<< <<")
    return text


def _wrap(name: str, body: str) -> str:
    if "\n" in body or len(name) + len(body) > 90:
        return f"{name} ==\n" + "\n".join("    " + ln for ln in body.split("\n"))
    return f"{name} == {body}"


def _cfg(invariants, properties, uses_none) -> str:
    lines = ["SPECIFICATION Spec"]
    if uses_none:
        lines.append("CONSTANT PyNone = PyNone")
    for inv in invariants:
        lines.append(f"INVARIANT {inv}")
    for prop in properties:
        lines.append(f"PROPERTY {prop}")
    lines.append("CHECK_DEADLOCK TRUE")
    return "\n".join(lines) + "\n"


def _header(name, sources) -> list[str]:
    out = [f"---- MODULE {name} ----", "EXTENDS Integers, Sequences, FiniteSets, TLC", ""]
    for title, listing in sources:
        out.append(f"\\* Line numbers of {title}:")
        for n, text in listing:
            out.append(f"\\*   {n:>3}  {text}")
        out.append("")
    return out


def _checks_block(defs: list[CheckDef], wrap=None) -> tuple[list[str], list[str]]:
    blocks, names = [], []
    for c in defs:
        text = wrap(c.text) if wrap else c.text
        block = _wrap(c.name, text)
        if c.comment:
            block = f"\\* {c.comment}\n{block}"
        blocks.append(block)
        names.append(c.name)
    return blocks, names


def single_module(name: str, t: FunctionTranslator, shared: dict, consts: dict,
                  tables: list[str]) -> ModuleText:
    """A spec for one function running alone."""
    module = t.module
    var_names = ["pc"]
    var_names += [t.names[p] for p in t.params]
    var_names += [t.names[g] for g in shared]
    local_list = t.locals + t.finally_vars()
    var_names += [t.names[x] for x in local_list]

    blocks, tops, races = t.render_lines(var_names)
    checks = t.check_texts()
    init_parts = t.init_parts()

    defs = Definitions()
    domain_sets = {}
    for pname in t.params:
        domain_sets[pname] = t.spec.domains[pname].define(t.names[pname], defs)

    init = []
    for pname in t.params:
        init.append(f"{t.names[pname]} \\in {domain_sets[pname]}")
    init += list(t.spec.filters)
    for g, value in shared.items():
        init.append(f"{t.names[g]} = {python_to_tla(value, module.fresh('k'))}")
    extra_vars = {var for var, _ in init_parts["extras"]}
    for x in t.locals:
        if x not in extra_vars:
            init.append(f"{t.names[x]} = {default_tla(t.default_types.get(x, t.types.of(None)))}")
    for x in t.finally_vars():
        init.append(f"{x} = 0")
    for var, text in init_parts["extras"]:
        init.append(f"{t.names[var]} = {text}")
    init.append(f"pc = {init_parts['pc']}")
    if any("PyNone" in line for line in init):
        module.uses_none = True

    invariants_blocks, invariants = _checks_block(checks)
    properties, prop_blocks = [], []
    if t.spec.termination:
        properties.append("Termination")
        prop_blocks.append("Termination == <> (pc < 0)")

    size = 1
    for d in t.spec.domains.values():
        size *= d.size()

    out = _header(name, [(f"{t.name}", t.num.listing)])
    out += _definitions(module, defs, consts, t, tables)
    out.append("VARIABLES " + ", ".join(var_names))
    out.append("vars == <<" + ", ".join(var_names) + ">>")
    out.append("")
    out.append("Init ==\n" + conj_list(init, 4))
    out.append("")
    out += [b + "\n" for b in blocks]
    out.append("Done ==\n    /\\ pc < 0\n    /\\ UNCHANGED vars\n")
    out.append("Next ==\n" + disj_list(tops + ["Done"], 4) + "\n")
    out.append("Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)\n")
    for b in invariants_blocks + prop_blocks:
        out.append(b + "\n")
    out.append("====")
    text = _finish("\n".join(out), module) + "\n"
    _check_count(module, size)
    return ModuleText(name, text, _cfg(invariants, properties, module.uses_none), size,
                      invariants, properties)


def _definitions(module, defs: Definitions, consts: dict, t, tables) -> list[str]:
    out = []
    lib_blocks = module.lib.render()
    if lib_blocks:
        out += lib_blocks
        out.append("")
    if defs.lines:
        out += [_wrap(n, d) for n, d in defs.lines]
        out.append("")
    if consts:
        for g, value in consts.items():
            out.append(_wrap(t.names[g], python_to_tla(value, module.fresh("k"))))
        out.append("")
    if tables:
        out += tables
        out.append("")
    return out


def _check_count(module, size):
    if size > MAX_INITIAL_STATES:
        module.warn(EXCESSIVE_WARNING)
        module.warn(UPPER_BOUND_NOTE)


def concurrent_module(name: str, procs: list[str], translators: dict[str, FunctionTranslator],
                      shared: dict, consts: dict, tables: list[str], mutex: dict[str, list[int]],
                      prefixed: bool) -> ModuleText:
    """A spec of several processes; procs[k] names the function process k runs."""
    first = next(iter(translators.values()))
    module = first.module
    names = first.names
    funcs = list(translators)
    procs_of = {f: [k for k, g in enumerate(procs) if g == f] for f in funcs}
    n = len(procs)

    def procs_name(f):
        return "Procs" if not prefixed else f"{f}Procs"

    params: list[str] = []
    locals_: list[str] = []
    for f, t in translators.items():
        for p_ in t.params:
            if p_ not in params:
                params.append(p_)
        for x in t.locals + t.finally_vars():
            if x not in locals_ and x not in params:
                locals_.append(x)
    var_names = ["pc"] + [names[p_] for p_ in params] + [names[g] for g in shared] \
        + [names[x] for x in locals_]

    blocks, proc_defs, race_lines = [], [], []
    for f, t in translators.items():
        b, tops, races = t.render_lines(var_names)
        blocks += b
        pname = f"{f}_Proc" if prefixed else "Proc"
        body = " \\/ ".join(f"{top}(self)" for top in tops) if tops else "FALSE"
        proc_defs.append(_wrap(f"{pname}(self)", body))
        for number, reads, writes in races:
            if reads and writes:
                label = f"{number} ({f})" if prefixed else str(number)
                if label not in race_lines:
                    race_lines.append(label)
    if prefixed:
        arms = [f"(self \\in {procs_name(f)} /\\ {f}_Proc(self))" for f in funcs]
        proc_defs.append("Proc(self) ==\n" + disj_list(arms, 4))

    if race_lines:
        lines = ("lines " if len(race_lines) > 1 else "line ") + ", ".join(race_lines)
        message = RACE_WARNING.format(lines=lines, them="them" if len(race_lines) > 1 else "it")
        if len(race_lines) == 1:
            message = message.replace(" read and write ", " reads and writes ")
        module.warn(message)

    defs = Definitions()
    domain_sets: dict[tuple[str, str], str] = {}
    for f, t in translators.items():
        for p_ in t.params:
            if p_ == "pid":
                continue
            prefix = f"{f}_{names[p_]}" if prefixed else names[p_]
            domain_sets[(f, p_)] = t.spec.domains[p_].define(prefix, defs)

    def per_proc(values: dict[int, str]) -> str:
        distinct = set(values.values())
        if len(distinct) == 1:
            return f"[self \\in Procs |-> {distinct.pop()}]"
        if prefixed:
            by_func = {}
            for f in funcs:
                texts = {values[k] for k in procs_of[f]}
                if len(texts) != 1:
                    break
                by_func[f] = texts.pop()
            else:
                arms = " [] ".join(f"self \\in {procs_name(f)} -> {v}" for f, v in by_func.items())
                return f"[self \\in Procs |-> CASE {arms}]"
        arms = " [] ".join(f"self = {k} -> {v}" for k, v in values.items())
        return f"[self \\in Procs |-> CASE {arms}]"

    init = []
    for p_ in params:
        tn = names[p_]
        if p_ == "pid" and all("pid" in translators[f].params for f in funcs):
            init.append(f"{tn} = [self \\in Procs |-> self]")
            continue
        sets = {}
        for k, f in enumerate(procs):
            t = translators[f]
            if p_ not in t.params:
                sets[k] = None
            elif p_ == "pid":
                sets[k] = "pid"
            else:
                sets[k] = domain_sets[(f, p_)]
        if len(set(sets.values())) == 1 and None not in sets.values():
            init.append(f"{tn} \\in [Procs -> {next(iter(sets.values()))}]")
            continue
        bound = {k: module.fresh(f"{tn}{k}") for k, s in sets.items() if s not in (None, "pid")}
        values = {}
        for k, s in sets.items():
            values[k] = "PyNone" if s is None else ("self" if s == "pid" else bound[k])
            if s is None:
                module.uses_none = True
        exists = ", ".join(f"{bound[k]} \\in {sets[k]}" for k in bound)
        assign = f"{tn} = {per_proc(values)}"
        init.append(f"\\E {exists} : {assign}" if bound else assign)
    init += [flt for t in translators.values() for flt in t.spec.filters]
    for g, value in shared.items():
        init.append(f"{names[g]} = {python_to_tla(value, module.fresh('k'))}")
    entries = {f: translators[f].init_parts() for f in funcs}
    for x in locals_:
        values = {}
        for k, f in enumerate(procs):
            t = translators[f]
            extra = dict(entries[f]["extras"])
            if x in extra:
                values[k] = extra[x]
            elif x in t.locals:
                values[k] = default_tla(t.default_types.get(x, t.types.of(None)))
            elif x in t.finally_vars():
                values[k] = "0"
            else:
                values[k] = "PyNone"
                module.uses_none = True
        init.append(f"{names.get(x, x)} = {per_proc(values)}")
    init.append(f"pc = {per_proc({k: str(entries[f]['pc']) for k, f in enumerate(procs)})}")
    if any("PyNone" in line for line in init):
        module.uses_none = True

    inv_blocks, invariants = [], []
    for f, t in translators.items():
        checks = t.check_texts()
        for c in checks:
            if prefixed:
                c.name = f"{f}_{c.name}"
        procs_ref = procs_name(f)
        b, names_ = _checks_block(checks, lambda text, r=procs_ref: f"\\A self \\in {r} : {text}")
        inv_blocks += b
        invariants += names_

    p_, q_ = module.fresh("p"), module.fresh("q")
    crit_defs = []
    if prefixed:
        arms = " [] ".join(f"{p_} \\in {procs_name(f)} -> {{{', '.join(map(str, mutex[f]))}}}"
                           for f in funcs)
        crit_defs.append(f"CriticalLines({p_}) == CASE {arms}")
        in_crit = lambda x: f"pc[{x}] \\in CriticalLines({x})"
    else:
        lines = "{" + ", ".join(map(str, mutex[funcs[0]])) + "}"
        in_crit = lambda x: f"pc[{x}] \\in {lines}"
    crit_defs.append(f"MutualExclusion ==\n    \\A {p_}, {q_} \\in Procs : {p_} # {q_} => "
                     f"~({in_crit(p_)} /\\ {in_crit(q_)})")
    invariants.append("MutualExclusion")

    properties, prop_blocks = [], []
    term_funcs = [f for f, t in translators.items() if t.spec.termination]
    if term_funcs:
        properties.append("Termination")
        if len(term_funcs) == len(funcs):
            prop_blocks.append("Termination == <> (\\A self \\in Procs : pc[self] < 0)")
        else:
            sets = " \\cup ".join(procs_name(f) for f in term_funcs)
            prop_blocks.append(f"Termination == <> (\\A self \\in {sets} : pc[self] < 0)")

    size = 1
    for f in procs:
        for d in translators[f].spec.domains.values():
            size *= d.size()

    sources = [(f"{f}", translators[f].num.listing) for f in funcs]
    out = _header(name, sources)
    out += _definitions(module, defs, consts, first, tables)
    out.append("Procs == " + ("{0}" if n == 1 else f"0..{n - 1}"))
    if prefixed:
        for f in funcs:
            out.append(f"{procs_name(f)} == {{{', '.join(map(str, procs_of[f]))}}}")
    out.append("")
    out.append("VARIABLES " + ", ".join(var_names))
    out.append("vars == <<" + ", ".join(var_names) + ">>")
    out.append("")
    out.append("Init ==\n" + conj_list(init, 4))
    out.append("")
    out += [b + "\n" for b in blocks]
    out += [d + "\n" for d in proc_defs]
    out.append("Done ==\n    /\\ \\A self \\in Procs : pc[self] < 0\n    /\\ UNCHANGED vars\n")
    if prefixed:
        arms = [f"(\\E self \\in {procs_name(f)} : {f}_Proc(self))" for f in funcs]
        out.append("Next ==\n" + disj_list(arms + ["Done"], 4) + "\n")
    else:
        out.append("Next == (\\E self \\in Procs : Proc(self)) \\/ Done\n")
    out.append("Spec == Init /\\ [][Next]_vars /\\ \\A self \\in Procs : WF_vars(Proc(self))\n")
    for b in inv_blocks + crit_defs + prop_blocks:
        out.append(b + "\n")
    out.append("====")
    text = _finish("\n".join(out), module) + "\n"
    _check_count(module, size)
    return ModuleText(name, text, _cfg(invariants, properties, module.uses_none), size,
                      invariants, properties)
