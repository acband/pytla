# pytla

_For notes on the design process of pytla, see 'design_process.ipynb'_

pytla translates Python functions into TLA+ specifications and model-checks them with
TLC. You tag a function with `@tla`, give every parameter a finite domain, and list the
properties you want checked. pytla writes one `.tla` and one `.cfg` file per function, and
TLC then explores every execution of the function for every input in the domains.

```python
from pytla import tla, Int

@tla(a=Int(0, 12), b=Int(0, 12),
     py_checks=["a >= 0 and b >= 0"],
     standard_checks=["termination"])
def gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a
```

```
$ pytla check gcd.py
  PASS    gcd                             169 initial, 351 states
```

## Contents

- [Installation](#installation)
- [Command line](#command-line)
- [The `@tla` tag](#the-tla-tag)
- [Domains](#domains)
- [Checks](#checks)
- [Line numbers](#line-numbers)
- [What the generated spec looks like](#what-the-generated-spec-looks-like)
- [Supported Python](#supported-python)
- [Calling other functions](#calling-other-functions)
- [Exceptions](#exceptions)
- [Concurrency](#concurrency)
- [Notable differences from Python](#notable-differences-from-python)
- [Errors and warnings](#errors-and-warnings)
- [Python API](#python-api)

## Installation

```
pip install <pytla_project directory>
pytla install-tlc          # downloads tla2tools.jar to ~/.pytla (TLC needs Java 11+)
```

Instead of `install-tlc`, you can point `$PYTLA_TLC_JAR` at an existing `tla2tools.jar`,
or pass `--tlc-jar` to `pytla check`. pytla needs Python 3.10 or newer and has no Python
dependencies.

## Command line

```
pytla translate FILE.py [-o DIR] [--only NAME]...
pytla check     FILE.py [-o DIR] [--only NAME]... [--tlc-jar JAR] [--workers N] [--timeout S] [-v]
pytla lines     FILE.py [--only NAME]...
pytla install-tlc [--dest PATH] [--version vX.Y.Z]
```

| Command | What it does |
|---|---|
| `translate` | Imports `FILE.py` and writes `NAME.tla` and `NAME.cfg` for every tagged function into `DIR` (default: a `tla/` folder next to the file). |
| `check` | Translates, then runs TLC on every spec and reports `PASS`/`FAIL` with the number of initial and distinct states. A failure prints TLC's error and counterexample trace (the first 60 lines; `-v` prints all of it). |
| `lines` | Prints the numbered lines of each function. Use these numbers in checks and to read traces. |
| `install-tlc` | Downloads the TLA+ tools. |

pytla imports your file to find the tagged functions, so the file's top-level code runs,
as it does when you import it yourself.

## The `@tla` tag

```python
@tla(param=Domain, ..., filters=[...], py_checks=[...], tla_checks=[...], standard_checks=[...])
```

| Field | Meaning |
|---|---|
| one keyword per parameter | The parameter's domain (required for every parameter). |
| `filters` | TLA+ boolean expressions over the parameters; only inputs satisfying all of them are checked. |
| `py_checks` | Conditions written in Python, checked by TLC. |
| `tla_checks` | Conditions written in TLA+, checked by TLC. |
| `standard_checks` | Ready-made checks: `"termination"`, and mutual exclusion for [concurrent](#concurrency) functions. |
| `domains` | A dict of domains, for a parameter whose name is also a field name (e.g. `domains={"filters": Int(0, 3)}`). |

The tag does not change the function: it stays an ordinary Python function you can call
and test. A function with no parameters can use a bare `@tla`. Default parameter values
are ignored for checking, so parameters with defaults still need a domain.

## Domains

Ranges are tuples and include both ends; explicit choices are lists.

| Domain | Values |
|---|---|
| `Int(1, 4)` or `Int((1, 4))` | 1, 2, 3, 4 |
| `Int([1, 4])` | 1 or 4 |
| `Bool()` | `False`, `True` |
| `Str("ab", len=(0, 2))` | strings over the characters `a`, `b` of length 0 to 2 |
| `List(Int(0, 3), len=(0, 4))` | lists of 0 to 4 elements, each from `Int(0, 3)` |
| `Tuple(Int(0, 3), len=[2])` | tuples, declared exactly like lists |
| `Set(Int(1, 4), len=(0, 2))` | sets of 0 to 2 elements (without `len`: every subset) |
| `Dict(keys=Str("ab", len=(1, 1)), values=Int(0, 2), len=(0, 2))` | dicts with 0 to 2 of the keys (without `len`: any number) |

`len` takes a tuple (a range of lengths) or a list (exact lengths): `len=(0, 4)` or
`len=[3, 5]`. `List`, `Tuple` and `Str` require `len`. There is no character type: a
character is `Str(alphabet, len=(1, 1))`. Domains nest: `List(Str("ab", len=(1, 2)), len=(0, 3))`.

Domains grow quickly. pytla computes the number of inputs before running TLC and warns
above 100,000 (the count ignores `filters`, so it is an upper bound).

Filters relate parameters to each other or restrict a domain, in TLA+:

```python
@tla(xs=List(Int(1, 4), len=(0, 4)), target=Int(0, 5),
     filters=[r"\A i \in 1..(Len(xs) - 1) : xs[i] <= xs[i + 1]"])   # sorted lists only
def binary_search(xs, target): ...
```

In TLA+, lists and strings are sequences indexed from 1, and a string is a sequence of
one-character strings (see [values](#values)).

## Checks

An entry of `py_checks` or `tla_checks` is either a condition string, checked in every
state, or a pair `(condition, lines)`, checked only when the function is about to run one
of those lines:

```python
py_checks=[
    "lo >= 0",                                 # every state
    ("lo <= hi", (3, 9)),                      # before running any of lines 3..9
    ("hi <= len(xs)", [4, 7]),                 # before line 4 and before line 7
    ("is_sorted(xs)", (-9, -1)),               # when the function has finished
]
```

Lines use the [generated numbering](#line-numbers). A tuple is a range, a list gives
exact lines. Finished states have negative numbers (`-1` for the first `return`, `-2` for
the second, ...), so `(-9, -1)` means "after the function returned". There are no open
ranges: write the bounds explicitly.

`py_checks` are Python expressions over the function's parameters, local variables and
globals, translated like the function body. They can call other `@tla` functions of the
same file (see [calling other functions](#calling-other-functions)), which makes it easy
to compare against a reference implementation that runs in real Python. `tla_checks` are
TLA+ expressions over the generated variables.

`standard_checks`:

| Entry | Check |
|---|---|
| `"termination"` | Every execution finishes (`<> (pc < 0)`). An infinite loop is reported as a violation. |
| `(["other"], lines)` | Mutual exclusion; see [concurrency](#concurrency). |

`assert` statements in the function become checks too, and a `raise` that nothing catches
becomes a check that fails when it is reached. If a function has no checks at all, pytla
warns. TLC always checks for deadlocks, which would indicate a bug in pytla itself.

Check names in the generated spec and in TLC's reports: `PyCheck1, PyCheck2, ...`,
`TlaCheck1, ...`, `AssertLine<n>`, `RaiseLine<n>`, `Termination`, `MutualExclusion`.

## Line numbers

The lines of a function body are numbered from 1, counting code lines only: blank lines,
comment lines and the docstring are skipped, so the numbers differ from the line numbers
in your editor. A statement spread over several lines takes one number. Every code line
gets a number, including `else:`, `elif ...:`, `try:`, `except ...:`, `finally:`,
`case ...:` and `global` lines. Nested function definitions are not numbered.

`pytla lines FILE.py` prints the numbering, and every generated `.tla` file lists it at
the top:

```
is_balanced:
     1  stack = []
     2  for i in range(len(s)):
     3  ch = s[i]
     4  if ch in "([":
     5  stack.append(ch)
     6  elif ch in PAIRS:
     7  if not stack or stack.pop() != PAIRS[ch]:
     8  return False
     9  return not stack
```

## What the generated spec looks like

Each numbered line becomes a TLA+ action `Line<n>`. A variable `pc` holds the number of
the next line to run; it starts at 1 and becomes negative when the function returns
(`-1` for the first `return` in the source, `-2` for the second, ..., one more for falling
off the end).

- **Variables**: `pc`, the parameters, globals the function changes, and every local
  variable. Parameters are chosen from their domains in `Init`. Locals start at the
  default value of their type (`0`, `FALSE`, `<< >>`, `{}`, `PyNone`), taken from the first
  value assigned to them in the source; a local whose type can't be inferred is an int.
- **Globals** the function only reads become constant definitions (`PAIRS == ...`).
  Globals it changes become variables starting at their module-level value.
- **Simple statements** are one step: `Line3 == pc = 3 /\ ... /\ pc' = 4 /\ UNCHANGED ...`.
- **`if`/`elif`/`else`** is decided at the `if` line: `Line4If`, `Line4If1`, ...,
  `Line4Else`, each guarded by its condition and the negation of all earlier ones.
  `Line4Else` is also the "no branch taken" step of an `if` without `else`.
- **`while`** has `Line2True` (enter the body) and `Line2False` (leave the loop).
- **`for i in range(...)`** has the same two steps; `i` is set to `start - step` on entry,
  `Line2True` adds `step`.
- **`match`** is decided at the `match` line: `Line4Case1`, `Line4Case2`, ...; `case _:` and
  "no case matched" are `Line4Else`.
- A line whose condition has a mutation on only some paths (e.g. `not stack or
  stack.pop() != PAIRS[ch]`) is split into one action per evaluation path:
  `Line7IfCond1`, `Line7IfCond2`, `Line7ElseCond2`.
- Inside a `try`, a line that can raise a caught exception is split into its normal path
  (`Line5Normal`) and one action per failure (`Line5Except1`, ...).
- `Next` is the disjunction of all lines and `Done` (a finished function stutters). The
  spec includes weak fairness: `Spec == Init /\ [][Next]_vars /\ WF_vars(Next)`.

### Values

| Python | TLA+ |
|---|---|
| `int`, `bool` | integers, `TRUE`/`FALSE` |
| `None` | the model value `PyNone` |
| `str` | a sequence of one-character strings: `"ab"` is `<<"a", "b">>`, `""` is `<< >>` |
| `list`, `tuple` | sequences: `[1, 2]` is `<<1, 2>>` |
| `set` | sets |
| `dict` | functions: `{"a": 1}` is `[k \in {<<"a">>} \|-> 1]` |

Indices are shifted by one where they are used (`xs[i]` becomes `xs[i + 1]`, with an
`IF i < 0 THEN ...` form for indices that might be negative). Helper operators that
reproduce Python behaviour (`PySlice`, `PyMod`, `PyContains`, `Put`, `Remove`, ...) are
added to a spec only when it uses them.

## Supported Python

**Statements**

| Statement | Notes |
|---|---|
| `x = e`, `a, b = b, a`, `a = b = 0`, `x: int = 0` | Tuple assignment computes every right-hand value first. Chained assignment assigns left to right. Annotations are ignored. |
| `x += e` (all supported operators) | |
| `xs[i] = v`, `d[k] = v`, `del xs[i]`, `del d[k]` | |
| `if` / `elif` / `else` | |
| `while` (with `else`) | |
| `for i in range(...)` (with `else`) | All `range` forms, any bound expressions, negative and variable steps. Only `range` loops. |
| `break`, `continue`, `return`, `pass`, `...` | Each is a step of its own. |
| `assert cond, "message"` | Becomes the check `AssertLine<n>`. |
| `raise`, `try` / `except` / `else` / `finally` | See [exceptions](#exceptions). |
| `match` | Literal, `\|`, capture and wildcard patterns, and guards. |
| `global` | |
| nested `def` | Must be tagged; see [calling other functions](#calling-other-functions). |
| `print(...)` | Produces no output; mutations in its arguments still happen. |

**Expressions**

| Expression | Notes |
|---|---|
| `+ - * // % **`, unary `-` | `+` and `*` also join and repeat strings and lists. `%` follows Python's sign rules. |
| `/` | Integer (floor) division, with a warning. |
| `& \| - ^` | On sets only. |
| `== != < <= > >=`, chains, `is`, `is not` | Collections compare as in Python (sets: `<` is proper subset). |
| `in`, `not in` | On strings it is a substring test. |
| `and`, `or`, `not` | Truthiness as in Python for every type. |
| `(x := e)` | |
| `[...]`, `(...)`, `{...}`, `{k: v}` | Nesting is fine. |
| slicing `xs[a:b:k]` | All forms. |
| f-strings | With `int`, `bool` and `str` values, no format specs. |
| string escapes | ASCII only. |

**Built-in functions**: `len`, `abs`, `min`, `max`, `sum`, `sorted`, `reversed`, `any`,
`all`, `list`, `tuple`, `set`, `dict`, `int`, `str`, `bool`, `ord`, `chr`, `isinstance`,
`print`. `sorted`, `min`, `max` and `list.sort` accept `key=lambda x: ...`; `sorted` and
`list.sort` accept `reverse=True`. `int(s)` converts a string of digits, `str(n)` an int or
bool. `isinstance` is decided at translation time from the inferred types.

**Methods**

| Type | Methods |
|---|---|
| `list` | `append`, `extend`, `pop()`, `pop(i)`, `index`, `count`, `copy`, `sort`, `reverse` |
| `tuple` | `index`, `count` |
| `set` | `add`, `remove`, `discard`, `update`, `union`, `intersection`, `difference`, `copy` |
| `dict` | `get`, `pop`, `setdefault`, `update`, `keys`, `values`, `items`, `copy` |
| `str` | `upper`, `lower`, `strip`, `split`, `join`, `replace`, `find`, `startswith`, `endswith`, `count` |

Not supported (translation stops with an error): floats, list/dict/set comprehensions
and generator expressions, `for` loops other than `for i in range(...)`, `enumerate`,
`zip`, conditional expressions (`a if c else b`), lambdas outside `key=`, bitwise
operators on ints, `list.insert`, `list.remove`, classes, imports inside the function,
`with` and file access, `nonlocal`, `yield`, `async`/`await`, recursion, semicolons,
`del` of a variable, sequence/mapping/class patterns in `match`, and `except ... as name`.

## Calling other functions

A function can call another function of the same file, including a nested one, if the
called function is tagged with `@tla` and its own domains:

```python
@tla(a=Int(0, 12), b=Int(0, 12))
def gcd(a, b): ...

@tla(xs=List(Int(1, 12), len=(1, 3)), py_checks=["g >= 1"])
def gcd_all(xs):
    g = xs[0]
    for i in range(1, len(xs)):
        g = gcd(g, xs[i])
    return g
```

The called function is checked first as its own spec. pytla then runs it in Python on
every input of its domain and puts the results in a lookup table (`gcdTable`); the call
becomes `gcdTable[<<g, xs[i + 1]>>]`. A call with an argument outside the called
function's domain is a TLC evaluation error, so choose the domains to cover the calls. If
the called function changes an argument (e.g. appends to a list), the table records the
new value and the caller's variable is updated. Inputs on which the called function
raises an exception are left out of the table.

A called function may not read or change globals that any function changes, and a nested
function may not read the enclosing function's variables: pass them as parameters.
Recursion (direct or mutual) is not supported.

## Exceptions

`raise` and `try`/`except`/`else`/`finally` behave as in Python, for built-in exception
classes:

- A `raise` inside a `try` jumps to the first `except` whose class matches (counting
  parent classes such as `Exception`, and a bare `except:`).
- Inside a `try` with a matching handler, these operations can fail and are split into a
  normal path and a failure path: indexing (`IndexError`, also `pop()` on an empty list),
  `d[k]`, `del d[k]` and `d.pop(k)` (`KeyError`), `//`, `/` and `%` (`ZeroDivisionError`),
  `xs.index(v)` and `int(s)` (`ValueError`).
- `finally` runs on every way out of the `try`: falling through, `return`, `break`,
  `continue`, and exceptions caught further out. When a `finally` block can be left in more
  than one way, pytla adds a variable `finally<n>` recording where to continue.
- Outside a matching `try`, a failing operation stops TLC with an evaluation error, and a
  `raise` becomes the check `RaiseLine<n>`, which fails as soon as the line is reached.

## Concurrency

Functions can run as interleaved processes sharing globals. Request a mutual exclusion
check in `standard_checks` with the list of the *other* processes and the lines of the
critical section:

```python
flag = [False, False]
turn = 0

@tla(standard_checks=[(["peterson"], [7]), "termination"])
def peterson(pid):
    global turn
    other = 1 - pid
    flag[pid] = True
    turn = other
    while flag[other] and turn == other:
        pass
    flag[pid] = False          # line 7: the critical section
```

- `(["peterson"], [7])` on `peterson` runs two copies of it; `(["peterson", "peterson"], [7])`
  runs three. Different functions list each other: `reader` lists `["writer"]` and
  `writer` lists `["reader"]`, each with its own critical lines. Every listed function
  must have the matching entry.
- Only the shared spec is written, named after the functions in file order joined by `_`
  (`peterson_peterson.tla`, `reader_writer.tla`).
- A parameter named `pid` receives the process number (0, 1, ... in file order) and needs no
  domain. `pid` is reserved: it is an error in a function without a mutual exclusion check.
- Globals follow Python's rules. A global that is assigned (with `global`) or mutated is one
  variable shared by all processes; a name assigned without `global` is a local of each
  process. Locals and parameters are functions over the processes (`other[self]`), and
  each line is an action of one process: `Line3(self)`. When different functions share a
  spec, their lines are prefixed: `reader_Line3(self)`.
- `MutualExclusion` checks that no two processes are in their critical lines at the same
  time. Each function's other checks and `termination` apply to its own processes. In
  `tla_checks` of a concurrent function, `self` is the process being checked and
  variables are written `x[self]`. Fairness is per process.
- Each line is one atomic step. pytla warns about lines that read and write shared
  variables in one step (`counter += 1`), since real threads can interleave inside them.

## Notable differences from Python

A translated function behaves like the Python function, except in these ways. Items
marked (warning) or (error) are reported by pytla.

**Results and checking**
- Return values are not recorded. A `return` only ends the function, so checks can't refer
  to what the function returns; check the variables instead.
- Only the inputs in the declared finite domains are checked (and only those passing
  `filters`).
- Where Python would hang in an infinite loop, TLC reports a `termination` violation, if
  that check is selected.

**Errors**
- Out-of-range indices and missing dict keys stop TLC with an evaluation error instead of
  raising `IndexError` / `KeyError` (unless a `try` catches them).
- `set.remove(v)` for an absent `v` does nothing, like `discard`; Python raises `KeyError`
  (warning).
- A `range` step of 0 is a translation error (literal step) or a TLC `Assert` failure
  (variable step), both with Python's message, rather than an exception at run time.
- Reading a local before its first assignment gives its type's default value; Python
  raises `UnboundLocalError`.

**Values**
- Aliasing is not modelled: `ys = xs` copies, so later changes to one don't affect the other
  (warning).
- Strings are sequences of one-character strings; TLC traces show `<<"(", "[">>` instead of
  `"(["`.
- String ordering, `ord`, `chr`, `upper` and `lower` only know the characters that appear
  in the function's string literals, alphabets and globals.
- A variable's type is fixed by the first value assigned to it in source order; a local
  whose type can't be inferred is treated as an int.
- Global constants are read once, at translation time. Globals the function reassigns start
  from their module-level value at translation time.
- Names that clash with TLA+ are renamed with a `py_` prefix: TLA+ keywords and standard
  operators (`Len`, `Int`, ...), names the generated spec uses (`pc`, `Init`, `Next`,
  `self`, `Line1`, names ending in `Valid`, `Table` or `Procs`, ...), names starting with
  `_` (`_` becomes `py__`), and function names (e.g. `py_Next.tla`). Your own names may not
  start with `py_`.
- `dict.values()` and `dict.items()` are not in insertion order (the order is fixed but
  arbitrary).

**Control flow**
- `for i in range(...)`: for an empty range, `i` ends at `start - step` (Python leaves it
  unchanged or unbound), and `stop` and `step` are re-evaluated on every pass (Python
  evaluates them once).
- Assigning to a `for` loop's index inside the loop changes where the loop continues
  (the next pass uses the assigned value plus `step`); in Python the next pass takes the
  next value of the `range` regardless.
- Each numbered line runs as one atomic step, including multi-line statements, and
  `break`, `continue` and `return` are steps of their own. With concurrency this hides races
  inside a line (`counter += 1` on a shared variable is atomic in the spec, but a separate
  read and write in real Python threads).

**Restrictions (errors)**
- Not supported: floats, list and dict comprehensions, `for` loops other than
  `for i in range(...)`, semicolons, and mutating and accessing the same object on one line
  outside a conditional (`xs.pop() + xs[0]`).
- `/` is floor division (warning); a list equals a tuple with the same elements (warning);
  `print` and similar calls produce no output (their mutations still run).
- Only the errors listed under [exceptions](#exceptions) can be caught by `except`; any
  other failure stops TLC with an evaluation error, even inside a `try`.

## Errors and warnings

Errors stop the translation of a function and point at the source line. Each starts with
the Python exception that best describes the problem.

| Problem | Message |
|---|---|
| float literal or value | `TypeError: float values are not supported by pytla; use integers.` |
| semicolon | `SyntaxError: semicolons are not supported by pytla; put each statement on its own line.` |
| list comprehension | `SyntaxError: list comprehensions are not supported by pytla; use a C-style for-loop (for i in range(len(x))) instead.` |
| dict comprehension | `SyntaxError: dictionary comprehensions are not supported by pytla; build the dictionary with a C-style for-loop instead.` |
| `for` not over `range` | `SyntaxError: only 'for i in range(...)' loops are supported by pytla; loop over indices instead (for i in range(len(x))).` |
| literal `range` step 0 | `ValueError: range() arg 3 must not be zero` |
| literal slice step 0 | `ValueError: slice step cannot be zero` |
| mutation and access on one line | `SyntaxError: in-line mutation and access of the same object is not supported by pytla; separate actions by declaring the mutated object into a different variable instead.` |
| mutation in an `assert` | `SyntaxError: mutation inside an assert condition is not supported by pytla; perform the mutation on its own line first.` |
| `i = a[i] = 0` | `SyntaxError: chained assignment where an indexed target uses another target of the same chain is not supported by pytla; split it into separate assignments.` |
| `del x` | `SyntaxError: 'del' of a variable is not supported by pytla; only 'del x[i]' and 'del d[k]' are.` |
| `with`, `open()` | `PermissionError: file and resource access is not supported by pytla.` |
| `nonlocal` | `SyntaxError: 'nonlocal' is not supported by pytla; pass values in as parameters instead.` |
| nested function reading outer variables, called function using changed globals | `NameError: a nested function may not access variables outside of its scope; pass them in as parameters instead.` |
| `class` | `SyntaxError: classes are not supported by pytla.` |
| `lambda` outside `key=` | `SyntaxError: lambdas are only supported by pytla as key= arguments of sorted(), min(), max() and list.sort(); define a named function instead.` |
| `import` in the function | `ImportError: imports are not supported inside a pytla function.` |
| `yield`, `async`, `await` | `SyntaxError: generators and async functions are not supported by pytla.` |
| recursion | `RecursionError: recursive calls are not supported by pytla.` |
| bitwise operator on ints | `TypeError: bitwise operators on integers are not supported by pytla.` |
| `a if c else b` | `SyntaxError: conditional expressions are not supported by pytla; use an if/else statement instead.` |
| `enumerate`, `zip` | `TypeError: enumerate() is not supported by pytla; use a C-style for-loop (for i in range(len(x))) instead.` |
| `list.insert`, `list.remove` | `AttributeError: list.insert() is not supported by pytla.` |
| `list(a_set)` | `TypeError: conversion from a set to a list is not supported by pytla; use sorted() instead.` |
| comparing different types | `TypeError: comparison between int and str is not supported by pytla.` |
| sequence, mapping or class pattern | `SyntaxError: sequence, mapping and class patterns are not supported by pytla; use literal, capture or wildcard patterns instead.` |
| non-ASCII string | `SyntaxError: non-ASCII escapes are not supported by pytla; use ASCII characters only.` |
| unsupported f-string | `SyntaxError: f-strings are only supported by pytla with int, bool and str values and no format specs.` |
| name starting with `py_` | `NameError: names starting with 'py_' are reserved by pytla; rename 'py_x'.` |
| missing domain | `TypeError: @tla on f: no domain given for parameter 'n'.` |
| `pid` without concurrency | `NameError: 'pid' is reserved by pytla for the process number of a mutual exclusion check; rename it in f.` |
| calling an untagged function | `TypeError: helper() must be tagged with @tla to be called from a pytla function.` |
| other unsupported syntax | `SyntaxError: ... is not supported by pytla.` |

Warnings let the translation continue:

| Situation | Message |
|---|---|
| no checks | `no invariant listed; consider adding some in py_checks or tla_checks.` |
| more than 100,000 inputs | `excessive initial states detected; consider stricter ranges on parameters.` `the count is taken before filters are applied, so it is an upper bound.` |
| `ys = xs` | `aliasing is not supported by pytla; ys will not be modified if xs is modified.` |
| `set.remove` | `set.remove() is translated like discard(): removing an absent element will not raise KeyError.` |
| `/` | `float division is not supported by pytla; '/' will be treated as integer division ('//') instead.` |
| shared-variable races | `lines 4, 7 read and write shared variables in one step; real Python threads may interleave inside them.` |
| list compared with tuple | `comparison between a list and a tuple is treated as a comparison between two lists by pytla; [1] == (1,) will be True, unlike in Python.` |
| no `pid` in a concurrent spec | `no 'pid' parameter found in f; name a parameter 'pid' to receive the process number (0, 1, ...).` |

## Python API

```python
from pytla import translate_file, check_file, line_listing

for spec in translate_file("prog.py", out_dir="tla"):
    print(spec.name, spec.ok, spec.tla_path, spec.warnings, spec.error)

for result in check_file("prog.py"):
    print(result.spec.name, result.ok, result.violated)   # e.g. "PyCheck1", "Termination"
```

`check_file` checks called functions before the functions that call them, and skips a
spec whose called functions failed. The domains (`Int`, `Bool`, `Str`, `List`, `Tuple`,
`Set`, `Dict`) also offer `size()` and `values()` for counting and enumerating inputs in
Python.

## Running the tests

```
pip install -e ".[test]"
PYTLA_TLC_JAR=/path/to/tla2tools.jar pytest
```

Tests that need TLC are skipped when Java or the jar is missing.
