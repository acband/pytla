# pytla design spec

Status: **design complete; implemented in pytla 1.0.0**. Section 13 records the decisions
made during implementation, which take precedence over earlier wording. Decisions are the user's; text marked *Suggestion* is Claude's
and is not adopted unless the user accepts it.

Legend: **[agreed]** decided and clear · **[pending Qn]** decided in principle,
waiting on clarification n · **[open]** not decided yet.

---

## 1. Line numbering and module structure

- D1.1 **[agreed]** Lines of the function body are numbered consecutively from 1,
  counting only code lines: blank lines, comment-only lines and the docstring are
  skipped. `elif`/`else` header lines are numbered but get no definition of their own.
  The numbers therefore do not match source line numbers.
- D1.2 **[agreed]** A statement spanning several physical lines takes one number; the
  next statement takes the next number.
- D1.3 **[agreed]** Semicolons are not allowed (translation stops with an error).
- D1.4 **[agreed]** Each numbered line is its own definition `Line<n>`, starting with
  `pc = n`. `pc` starts at 1 in `Init`.
- D1.5 **[agreed]** `Next` is the disjunction of all line definitions plus `Done`
  (D5.7).
- D1.6 **[agreed]** No `TypeOK`.
- D1.7 **[agreed]** Python names that clash with TLA+ are renamed by prefixing
  `py_`: TLA+ keywords, standard operators (`Len`, `Append`, `Head`, `Tail`, `SubSeq`,
  `Cardinality`, `Nat`, `Int`, ...), names the generated module uses (`pc`, `Init`,
  `Next`, `Spec`, `Done`, `Termination`, `Line<n>...`, `<param>Valid`,
  `<param>Alphabet`, `<param>ValMin`, helper operators such as `Put`), and `_`
  (becomes `py__`). A Python name that already starts with `py_` is an error. A function
  whose name clashes gets the prefix on its module and files too (`py_Next.tla`).

## 2. Variables and initial values

- D2.1 **[agreed]** `Init` contains every variable the function uses.
- D2.2 **[agreed]** Each local starts at the default value of its type, taken from the
  first value assigned to it in source order (even inside a branch). If the type can't
  be inferred, it is treated as an int (default `0`).
- D2.3 **[agreed]** Defaults: int `0`, bool `FALSE`, str `<< >>`, list `<< >>`,
  tuple `<< >>`, set `{}`, dict `<< >>` (the empty function), None `PyNone`.
  (There is no separate char type any more: D4.3.)
- D2.4 **[agreed]** Exceptions initialised to their real values: `pc` (1), reassigned
  globals (their module-level value), and a for-loop index whose loop is line 1
  (`start - step`, D5.5). Other loop indices start at the int default.
- D2.5 **[agreed]** Global constants the function reads become plain definitions
  (`PAIRS == ...`) before `Init`, provided they are never reassigned or mutated (checked
  before translation). A global that IS reassigned is treated like a normal variable that
  starts at its module-level value. Any supported type is allowed.
- D2.6 **[agreed]** Parameters are variables, chosen in `Init` from their domain and
  listed in `UNCHANGED` like any other variable.
- D2.7 **[agreed]** `None` is a model value: `CONSTANT PyNone`, set in the `.cfg` as
  `PyNone = PyNone`.

## 3. Parameters and domains

- D3.1 **[agreed]** Tag notation, nested constructors: `Int(...)`, `Bool()`,
  `Str("()[]x", len=...)`, `List(Int(1, 4), len=...)`, `Tuple(...)` (exactly like
  `List`), `Set(Str("ab", len=...), len=...)`, `Dict(keys=..., values=..., len=...)`.
  No `Char`: use `Str(alphabet, len=(1, 1))`.
  A tuple is a range, both ends included; a list is an explicit set of values:
  `Int((1, 4))` is 1..4, `Int(1, 4)` is shorthand for it, `Int([1, 4])` is exactly 1 or
  4. Lengths take the tuple or list directly: `len=(0, 4)` is 0..4, `len=[3, 5]` is
  exactly 3 or 5.
- D3.2 **[agreed]** Every parameter except booleans gets `Valid` definitions
  before `Init`, and `Init` contains `<name> \in <name>Valid` for each (ints included).
  Example for `xs=List(Int{1, 4}, len=(0, 4))`:
  ```
  xsValValid == {1, 4}
  xsLenValid == 0..4
  xsValid == UNION {[1..len -> xsValValid] : len \in xsLenValid}
  ```
  A range is written `lo..hi`, an explicit set `{a, b}`. Nested levels add `Val` once
  per level: for `ws=Set(Str("ab", len=(0, 2)), len=(0, 3))`: `wsLenValid` (set sizes),
  `wsValLenValid` (string lengths), `wsValValValid` (characters), `wsValValid` (all
  strings), `wsValid` (all sets). Strings use `sValValid` (not `sAlphabet`); dicts use
  `dKeyValid`, `dValValid`, `dLenValid`.
- D3.3 **[agreed]** Booleans: `flag=Bool()` in the tag, `flag \in BOOLEAN` in `Init`.
- D3.4 **[agreed]** Dict domains:
  `UNION {[K -> values] : K \in {S \in SUBSET keys : Cardinality(S) \in lo..hi}}`.
- D3.5 **[agreed]** The number of initial states is computed before running TLC;
  above 100,000 the package warns: "Excessive initial states detected, consider stricter
  ranges on parameters." The warning also says that the count is taken before `filters`
  are applied (an upper bound), since TLA+ filters can't be evaluated beforehand.
- D3.6 **[agreed]** Optional tag field `filters`: TLA+ boolean expressions over the
  parameter names, added as extra conjuncts to `Init` after the parameters are chosen
  (they can relate parameters to each other).

## 4. Values

- D4.1 **[agreed]** Floats are not supported (error).
- D4.2 **[agreed]** Booleans and sets are represented the natural way.
- D4.3 **[agreed]** There is no separate character type: a "character" is a string of
  length 1, as in Python. Every Python string is a sequence of one-character TLA+
  strings: `"("` is `<<"(">>`, `""` is `<< >>`, and `s[i]` becomes `<<s[i + 1]>>` (with
  the negative-index form for a variable `i`). Traces show strings as `<<"(", "[">>`.
- D4.4 **[agreed]** `x in s` for strings is a substring test, via the helper
  `PyContains(s, x) == \E k \in 0..(Len(s) - Len(x)) : SubSeq(s, k + 1, k + Len(x)) = x`.
  `in` on lists, sets and dicts keeps its normal meaning. Joining is `s \o t`.
- D4.5 **[agreed]** String ordering (`<`, `<=`, ...) uses a helper that compares
  character by character by Python character code (`ord`), with a table for the
  characters appearing in alphabets and literals. Emitted only when ordering is used.
- D4.7 **[agreed]** Dictionaries are standard TLA+ functions, accessed as `PAIRS[")"]`.
  Literals use the standard form
  `[k \in {")", "]"} |-> CASE k = ")" -> "(" [] k = "]" -> "["]`. When a dict is
  mutated, these helpers are emitted (and only then); `Put` is used for every
  assignment, new key or not:
  `Put(f, key, val) == [k \in (DOMAIN f) \cup {key} |-> IF k = key THEN val ELSE f[k]]`
  `Remove(f, key) == [k \in (DOMAIN f) \ {key} |-> f[k]]`
- D4.8 **[agreed]** Dictionary comprehensions are not supported (error).
- D4.9 **[agreed]** List comprehensions are not supported: translation stops with an
  error telling the user to use a C-style for-loop.
- D4.10 **[agreed]** Unsupported syntax in general stops translation with an error.

## 5. Statements and control flow

- D5.1 **[agreed]** A simple statement is one step: `pc = n`, `pc' = <next line>`,
  primed updates, `UNCHANGED` for every other variable.
- D5.2 **[agreed]** `if/elif/else` is decided entirely at the `if` line: one definition
  per branch (`Line4If`, `Line4If1`, `Line4If2`, ..., `Line4Else`). Each branch is guarded
  by its own condition AND the negation of every earlier condition, so only the first
  true branch can run, as in Python (S11b); the else is guarded by the negation of all and jumping to the first line
  of its body, even when that line is a `return`. `Line4` is their disjunction.
- D5.3 **[agreed]** After the last line of an if/elif/else branch, control goes to the
  first line after the whole block. After the last line of a while body, control
  returns to the `while` line.
- D5.4 **[agreed]** `while` is a binary decision at its line: `Line2True` (guard, enter
  body) and `Line2False` (negated guard, first line after the loop); `Line2` is their
  disjunction.
- D5.5 **[agreed]** Only `for i in range(...)` loops are supported (other
  for-loops: error). All `range` forms, any expressions as bounds, negative steps.
  Every step entering the loop from outside sets `i' = start - step` (`Init` does this
  if the loop is line 1). The loop line tests `i + step < stop` (`>` for a negative
  step; `IF step > 0 THEN ... ELSE ...` for a variable step), and only `LineNTrue`
  increments: `i' = i + step`. The body's last line and `continue` just jump back.
  Accepted deviations: an empty range leaves `i` at `start - step`; `stop` and `step`
  are re-read on each pass. A step of 0 is an error with Python's message
  ("ValueError: range() arg 3 must not be zero"): at translation time for a literal
  step; for a step that is written and is a variable, the loop line carries
  `Assert(step # 0, "ValueError: range() arg 3 must not be zero")`, so TLC stops with
  that message.
- D5.9 **[agreed]** Python errors the translator detects explicitly use Python's own
  error message.
- D5.5b **[agreed]** `break` and `continue` get their own `LineN` step. `continue`
  jumps back to the loop line; `break` jumps to the first line after the loop, or to
  the function's end (the same `-n` as the implicit end) if nothing follows.
- D5.6 **[agreed]** Return values are ignored (no `output` variable, no comparison with
  Python). Each `return` ends the function with `pc' = -n`, n numbering the return
  statements in source order. Reaching the end of the function without a return ends
  with `pc' = -(number of returns + 1)`.
- D5.7 **[agreed]** `Done == pc < 0 /\ UNCHANGED vars` is part of `Next`, so TLC's
  deadlock check stays on and reports only genuine stuck states (translator bugs).
- D5.8 **[agreed]** Sequences are indexed with `+1` at the point of access.

## 6. Checks and TLC options

- D6.1 **[agreed]** Optional tag fields `py_checks` (conditions in Python) and
  `tla_checks` (conditions in TLA+). An entry is a condition string (checked in every
  state) or a pair (condition, lines) checked only when `pc` is one of those lines
  (line 3 means `pc = 3`, just before line 3 runs). Lines use the generated numbering
  and follow the length notation: `(3, 5)` is lines 3..5, `[3, 5]` is lines 3 and 5
  only. There are no open ends: end states need an explicit negative range with
  regular integers, e.g. `(-999, -1)`.
- D6.2 **[agreed]** Optional tag field `standard_checks`, e.g. `["termination"]`. If
  `py_checks`, `tla_checks` and `standard_checks` are all empty, translation continues
  with the warning "No invariant listed. Consider adding some in py_checks or
  tla_checks."
- D6.3 **[agreed]** `Termination == <> (pc < 0)`.
- D6.4 **[agreed]** The spec always includes fairness:
  `Spec == Init /\ [][Next]_vars /\ WF_vars(Next)`.

## 6b. Mutation

- D6b.1 **[agreed]** Lists: `append`, `extend`, `pop()`, `pop(i)`, `xs[i] = v`,
  `del xs[i]` (not `insert`, `remove`). `pop(i)` uses the element itself where its value
  is needed (no new variable) and removes it in the primed list.
- D6b.2 **[agreed]** Sets: `add`, `remove`, `discard`. `remove` and `discard` translate
  the same (`s \ {v}`); using `remove` gives a warning that, unlike Python, removing an
  absent element is not an error.
- D6b.3 **[agreed]** Dicts: `d[k] = v` (`Put`), `del d[k]` (`Remove`), `d.get(k, default)`,
  `d.pop(k)`.
- D6b.4 **[agreed]** A mutation that only happens on some evaluation paths of a
  condition (e.g. `if not stack or stack.pop() != PAIRS[ch]:`) is supported, with no
  warning: the branch is split into one definition per path, named with `Cond`,
  numbered from 1 in evaluation order: `Line4IfCond1`, `Line4If1Cond2`,
  `Line4ElseCond1`, `Line2TrueCond1`, `Line2FalseCond1`. Index assignment stays an
  `EXCEPT`. Mutation and access of the same object on one line WITHOUT a condition
  remains an error: "In-line mutation and access of the same object is not supported.
  Consider separating actions by declaring the mutated object into a different
  variable."
- D6b.5 **[agreed]** Every non-literal index gets the negative-index form
  `xs[IF i < 0 THEN Len(xs) + i + 1 ELSE i + 1]`; literal indices are translated
  directly. An out-of-range index is a TLC evaluation error.
- D6b.6 **[agreed]** Every slice uses the helper `PySlice` (verified against Python on
  5,880 cases), because `SubSeq` silently gives wrong results for negative or
  out-of-range bounds.
- D6b.7 **[agreed]** Aliasing (`ys = xs` for a list/set/dict) is translated as a copy,
  with the warning "TLA+ does not support aliasing, ys will not be modified if xs is
  modified."

## 9. Notable differences from Python

Behaviour of a translated function that differs from running it in Python. Items marked
(warning) or (error) are reported by the translator.

**Results and checking**
- Return values are not recorded. A `return` only ends the function (`pc' = -n`), so
  checks can't refer to what the function returns.
- Only the inputs in the declared finite domains are checked (and only those passing
  `filters`).
- Where Python would hang in an infinite loop, TLC instead reports a `termination`
  violation, if that check is selected.

**Errors**
- Out-of-range indices and missing dict keys stop TLC with an evaluation error instead
  of raising `IndexError` / `KeyError`.
- `set.remove(v)` for an absent `v` does nothing, like `discard`; Python raises
  `KeyError` (warning).
- A `range` step of 0 is a translation error (literal step) or a TLC `Assert` failure
  (variable step), both with Python's message, rather than an exception at run time.
- Reading a local before its first assignment gives its type's default value; Python
  raises `UnboundLocalError`.

**Values**
- Aliasing is not modelled: `ys = xs` copies, so later changes to one don't affect the
  other (warning).
- Strings are sequences of one-character strings; TLC traces show `<<"(", "[">>`
  instead of `"(["`.
- String ordering only knows the characters that appear in alphabets and literals.
- A variable's type is fixed by the first value assigned to it in source order; a
  local whose type can't be inferred is treated as an int.
- Global constants are read once, at translation time. Globals the function reassigns
  start from their module-level value at translation time.
- Names that clash with TLA+ are renamed with a `py_` prefix (including `_`, which
  becomes `py__`, and function names, e.g. `py_Next.tla`).

**Control flow**
- `for i in range(...)`: for an empty range, `i` ends at `start - step` (Python leaves
  it unchanged or unbound), and `stop` and `step` are re-evaluated on every pass
  (Python evaluates them once).
- Each numbered line runs as one atomic step, including multi-line statements, and
  `break`, `continue` and `return` are steps of their own. With concurrency this hides
  races inside a line (`counter += 1` on a shared variable is atomic in the spec, but a
  separate read and write in real Python threads).

**Restrictions (errors)**
- Not supported: floats, list and dict comprehensions, `for` loops other than
  `for i in range(...)`, semicolons, and mutating and accessing the same object on one
  line outside a conditional.
- `/` is floor division (warning); a list equals a tuple with the same elements
  (warning); `print` and similar calls produce no output (their mutations still run).
- Only the errors listed in S9 can be caught by `except`; any other failure stops TLC
  with an evaluation error, even inside a `try`.

## 10. Supported syntax

Each item: **support**, **reject** (translation error, section 11) or **ignore**.

**Statements**
- S1 **[agreed]** support: `+=`, `-=`, `*=`, `//=`, `%=` (and the other supported
  operators).
- S2 **[agreed]** support: tuple assignment and unpacking, using the tuple logic
  (all right-hand values computed first).
- S3 **[agreed]** support: chained assignment `a = b = 0`, assigned left to right as
  Python does. A chain whose indexed target uses another target of the same chain
  (`i = a[i] = 0`) is an error.
- S4 **[agreed]** support: annotated assignment and type hints (annotations ignored).
- S5 **[agreed]** support: `pass` and `...` each get their own line definition that
  only moves `pc` to the next line in normal flow (e.g. back to the loop line).
- S6 **[agreed]** support: `assert cond` gets its own pass-like line definition, and
  `(cond, [n])` is added to `py_checks` (n = its line), named `AssertLine<n>`, with the
  assert's message as a comment above it. Mutation inside an assert condition is an
  error.
- S7 **[agreed]** support: `while ... else` / `for ... else`. `LineNFalse` goes to the
  first line of the `else` body; `break` goes to the first line after the whole loop
  (skipping the `else`); the `else:` header is numbered without a definition.
- S8 **[agreed]** reject: `del x` of a plain variable.
- S9 **[agreed]** support `raise` and `try/except/else/finally`, as in Python:
  - Level 1: an explicit `raise` inside a `try` jumps to the first line of the first
    `except` whose exception type matches (by class name, counting parent classes such
    as `Exception`, and bare `except:`).
  - Level 2: inside a `try` with a matching handler, a line containing an operation that
    can fail is split, like `Cond`, into its normal path and one path per failure,
    named `Line<n>Except1`, `Line<n>Except2`, ... in Python's evaluation order (each
    failure path requires the earlier operations to succeed). Recognised failures:
    IndexError (indexing, `pop` on an empty list), KeyError (`d[k]`, `del d[k]`,
    `d.pop(k)`), ZeroDivisionError (`//`, `/`, `%`), ValueError (`xs.index(v)` with `v`
    absent, `int(s)` of a non-digit string).
  - `finally` runs on every path out of the `try`; a try `else` block runs when the try
    body completes. `try:`, `except ...:`, `else:`, `finally:` headers are numbered
    without definitions.
  - Outside `try`, or with no matching handler: failures stay TLC evaluation errors, and
    an uncaught `raise` is the check `(False, [n])` (`pc = n => FALSE`), named
    `RaiseLine<n>`, with Python's exception message as a comment above it.
  - Check names in general: `PyCheck1, ...`, `TlaCheck1, ...`, `AssertLine<n>`,
    `RaiseLine<n>`. No try warning.
- S10 **[agreed]** reject: `with`, and any access to other files.
- S11 **[agreed]** support `match`, decided at the `match` line: `Line4Case1`,
  `Line4Case2`, ..., each guarded by its pattern (and its `if` guard) and by the negation
  of all earlier cases; `case _:` is `Line4Else`; no match goes to the first line after
  the block. `case` headers are numbered without definitions. Patterns: literals, `|`,
  `_`, capture names (assigned in the same step), guards. Sequence, mapping and class
  patterns are errors.
- S12 **[agreed]** `global` is now allowed (C1); `nonlocal` stays rejected. D2.5's
  "reassigned global becomes a variable" applies to globals assigned via `global` and
  to mutated globals.
- S13 **[agreed]** support nested `def` and calls to other functions in the same
  file. Each called function needs its own `@tla` tag with domains; it is verified
  first as its own spec, then run in Python over its domain to build a lookup table
  (`helperTable == [a \in helperArgsValid |-> result]`); a call `helper(x)` becomes
  `helperTable[<<x>>]` (an argument outside the domain is a TLC evaluation error). If the
  helper mutates an argument, the table also records the argument's new value, and the
  calling line updates the caller's variable passed in that position. A nested function that reads variables outside its scope, or a function that reads a
  mutated global, is an error (section 11). Reject `class`, `import`; `lambda` only as a
  `key=` argument (B2).
- S14 **[agreed]** ignore: `print(...)` and similar calls (treated as `pass`), except
  that any mutation inside their arguments is still carried out (`print(xs.pop())` pops).
- S15 **[agreed]** reject: `yield`, `async`, `await`.
- S16 **[agreed]** reject: recursion (calls otherwise as S13).

**Expressions**
- E1 **[agreed]** support: `+ - * // % **`, unary `-`. `/` is integer division
  (floor, like `//`) with a warning (section 11). `%` with a divisor that isn't a
  positive literal uses the helper `PyMod(a, b) == a - b * (a \div b)`, which gives
  Python's result for every sign (TLC's own `%` differs for negative divisors).
  `x ** -n` is left to TLC's evaluation error.
- E2 **[agreed]** reject bitwise operators on ints; support `& | - ^` on sets
  (`\cap`, `\cup`, `\`, symmetric difference).
- E3 **[agreed]** support: comparisons, including chains, evaluated left to right.
- E4 **[agreed]** support: `is` / `is not` (translated as `=` / `#`).
- E5 **[agreed]** support: `and`, `or`, `not`. Truthiness is written per type, inline:
  int `x # 0`, bool `x`, str/list/tuple/dict `x # << >>`, set `x # {}`, None `FALSE`.
- E6 **[agreed]** reject: conditional expression `a if c else b`.
- E7 **[agreed]** support: walrus `(x := e)` (an assignment in the step that evaluates
  it).
- E8 **[agreed]** support: `in` / `not in`.
- E9 **[agreed]** support: collection literals, nesting, `set()`, and comparisons
  between collections, evaluated as Python does. A list compared with a tuple is
  supported (same TLA+ value) with a warning, since `[1] == (1,)` becomes TRUE. Other
  mixed-type comparisons are errors naming both types (section 11). `<` on lists and
  tuples is element by element (ordering helper); `<` / `<=` on sets are proper subset /
  subset.
- E10 **[agreed]** support: string escapes (`\n`, `\t`, `\"`, `\\`, ...), each its
  own character; non-ASCII escapes (`\u00e9`) are errors. f-strings: ints, bools and
  strings only, no format specs, no lists; `str(x)` for the same types.

**Built-in functions**
- B1 **[agreed]** support: `len`, `abs`, `min`, `max`, `sum`.
- B2 **[agreed]** support: `sorted(xs)` as `SortSeq(xs, LAMBDA a, b : a < b)` (TLC
  module), strings via the ordering helper; `reverse=True` supported; a set is turned
  into a sequence first; `reversed`, `xs.sort()`, `xs.reverse()` follow. `key=` takes a
  lambda: `sorted(xs, key=lambda x: -x)` is `SortSeq(xs, LAMBDA a, b : -a < -b)`. Lambdas
  are supported ONLY as `key=` arguments of `sorted`, `min`, `max`, `xs.sort()`.
- B3 **[agreed]** support: `any`, `all`.
- B4 **[agreed]** reject: `enumerate`, `zip` (the message suggests a C-style for-loop).
- B5 **[agreed]** support: without arguments, `list()`, `set()`, `tuple()`, `dict()`,
  `int()`, `str()`, `bool()` give the default values. With arguments: `set(xs)` the set
  of elements, `list(s)` / `tuple(xs)` unchanged, `str(n)` the digits helper, `int(s)`
  of a digit string its number, `bool(x)` truthiness, `dict(pairs)` a function (later
  pairs win, as in Python). `list(set)` is an error: "Error: Conversion from a set to a
  list is not supported" (restyled in section 11). `isinstance` is decided at translation time from the inferred
  types (`isinstance(True, int)` is TRUE, as in Python).
- B6 **[agreed]** support: `ord`, `chr`, using the character-code table (D4.5); `chr`
  of a code not in the table is a TLC evaluation error.

**Methods**
- M1 **[agreed]** support: list `extend`, `index`, `count`, `copy`, `sort`,
  `reverse`.
- M2 **[agreed]** support: set `union`, `intersection`, `difference`, `update`, `copy`.
- M3 **[agreed]** support: dict `keys`, `values`, `items`, `setdefault`, `update`,
  `copy`.
- M4 **[agreed]** support: str `upper`, `lower`, `strip`, `split`, `join`, `replace`,
  `find`, `startswith`, `endswith`, `count` (via helper operators).

**Parameters**
- P1 **[agreed]** ignore default parameter values for verification (parameters with
  defaults still need a domain); keyword arguments don't apply.

## 11. Error and warning messages

Style (user's): Python exception name for errors, then lowercase text; clauses joined
with a semicolon; "by pytla" where it reads naturally. Where Python has its own
message, it is used verbatim. `{x}` marks text filled in by the translator.

Errors (translation stops):

| Case | Message |
|---|---|
| float literal or value | `TypeError: float values are not supported by pytla; use integers.` |
| semicolon | `SyntaxError: semicolons are not supported by pytla; put each statement on its own line.` |
| list comprehension | `SyntaxError: list comprehensions are not supported by pytla; use a C-style for-loop (for i in range(len(x))) instead.` |
| dict comprehension | `SyntaxError: dictionary comprehensions are not supported by pytla; build the dictionary with a C-style for-loop instead.` |
| for-loop not over `range` | `SyntaxError: only 'for i in range(...)' loops are supported by pytla; loop over indices instead (for i in range(len(x))).` |
| literal `range` step 0 | `ValueError: range() arg 3 must not be zero` (Python's) |
| literal slice step 0 | `ValueError: slice step cannot be zero` (Python's) |
| mutation and access on one line | `SyntaxError: in-line mutation and access of the same object is not supported by pytla; separate actions by declaring the mutated object into a different variable instead.` (user's) |
| mutation in an assert condition | `SyntaxError: mutation inside an assert condition is not supported by pytla; perform the mutation on its own line first.` |
| chained assignment using another target (`i = a[i] = 0`) | `SyntaxError: chained assignment where an indexed target uses another target of the same chain is not supported by pytla; split it into separate assignments.` |
| `del` of a plain variable | `SyntaxError: 'del' of a variable is not supported by pytla; only 'del x[i]' and 'del d[k]' are.` |
| `with`, `open()`, file access | `PermissionError: file and resource access is not supported by pytla.` |
| `nonlocal` | `SyntaxError: 'nonlocal' is not supported by pytla; pass values in as parameters instead.` |
| nested function reading outer variables, or a function reading a mutated global | `NameError: a nested function may not access variables outside of its scope; pass them in as parameters instead.` |
| `class` | `SyntaxError: classes are not supported by pytla.` |
| `lambda` outside a `key=` argument | `SyntaxError: lambdas are only supported by pytla as key= arguments of sorted(), min(), max() and list.sort(); define a named function instead.` |
| `import` in the function | `ImportError: imports are not supported inside a pytla function.` |
| `yield`, `async`, `await` | `SyntaxError: generators and async functions are not supported by pytla.` |
| recursion (direct or mutual) | `RecursionError: recursive calls are not supported by pytla.` |
| bitwise operator on ints | `TypeError: bitwise operators on integers are not supported by pytla.` |
| `a if c else b` | `SyntaxError: conditional expressions are not supported by pytla; use an if/else statement instead.` |
| `enumerate`, `zip` | `TypeError: enumerate() is not supported by pytla; use a C-style for-loop (for i in range(len(x))) instead.` (same for zip) |
| list `insert`, `remove` | `AttributeError: list.insert() is not supported by pytla.` (same for remove) |
| `list(set)` | `TypeError: conversion from a set to a list is not supported by pytla; use sorted() instead.` |
| mixed-type comparison (other than list/tuple) | `TypeError: comparison between {type a} and {type b} is not supported by pytla.` |
| sequence, mapping or class pattern in `match` | `SyntaxError: sequence, mapping and class patterns are not supported by pytla; use literal, capture or wildcard patterns instead.` |
| non-ASCII string escape | `SyntaxError: non-ASCII escapes are not supported by pytla; use ASCII characters only.` |
| f-string format spec or list value | `SyntaxError: f-strings are only supported by pytla with int, bool and str values and no format specs.` |
| name starting with `py_` | `NameError: names starting with 'py_' are reserved by pytla; rename '{name}'.` |
| missing parameter domain | `TypeError: @tla on {function}: no domain given for parameter '{name}'.` |

Warnings (translation continues):

| Case | Message |
|---|---|
| no checks at all | `no invariant listed; consider adding some in py_checks or tla_checks.` (user's) |
| many initial states | `excessive initial states detected; consider stricter ranges on parameters.` followed by: `the count is taken before filters are applied, so it is an upper bound.` (user's) |
| aliasing | `aliasing is not supported by pytla; {ys} will not be modified if {xs} is modified.` (user's) |
| `set.remove` | `set.remove() is translated like discard(): removing an absent element will not raise KeyError.` (user's) |
| `/` used | `float division is not supported by pytla; '/' will be treated as integer division ('//') instead.` |
| shared-variable races (concurrency) | `lines {4, 7} read and write shared variables in one step; real Python threads may interleave inside them.` |
| list compared with tuple | `comparison between a list and a tuple is treated as a comparison between two lists by pytla; [1] == (1,) will be True, unlike in Python.` |

## 12. Concurrency

- C0 **[agreed]** A `standard_checks` entry `(functions, critical lines)` requests a
  mutual exclusion check between the listed functions, run as interleaved processes.
  The functions field is a list of names (strings), which allows three or more
  processes and may include the function itself. Every listed function must have the
  matching entry, otherwise it is an error. Critical lines use the usual notation
  (tuple = range, list = exact lines); each function gives its own.
- C1 **[agreed]** `global` is allowed everywhere (this replaces S12's rejection of
  `global`); `nonlocal` stays rejected. Scoping follows Python exactly: a module-level
  name can be read or mutated without `global`, but assigning to it without `global`
  makes it a local of the function (each process then has its own). A global that is assigned or mutated is a single
  shared variable starting at its module-level value; read-only globals stay
  definitions. Globals are never per-process.
- C2 **[agreed]** Every local and parameter is a function over the processes (like
  `flag` in `other.tla`), read as `x[k]` and updated as `x' = [x EXCEPT ![k] = ...]`; one
  parameterised definition per line, `Line3(k)`. Replaces the `<func>1_<var>` naming.
- C2b **[agreed]** Fixed convention: a parameter named `pid` (process identifier)
  receives the process number (0, 1, ...) and needs no domain in the tag (a given one is
  ignored). `pid` is reserved: it is an error as a parameter of a function without a
  mutual exclusion check. If no function in a concurrent spec has `pid`, a warning
  explains the convention: `no 'pid' parameter found in {function}; name a parameter
  'pid' to receive the process number (0, 1, ...).`
- C2c **[agreed]** Variables are never prefixed: a local or parameter `x` is one function
  over all processes (`x[0]` may be an int for one function and `x[1]` a list for
  another; each parameter is chosen from its own function's domain). When a spec
  contains different functions, line definitions are prefixed with the function name
  (`reader_Line3(k)`); a spec of one repeated function needs no prefixes.
- C3 **[agreed]** The check is: no two processes are in their critical lines at once.
- C4 **[agreed]** Only the shared spec is produced for the grouped functions (no
  single-process specs).
- C5 **[agreed]** `pc` is a function over processes numbered from 0 in file order
  (`Procs == {0, 1}`; line numbers inside `pc` still start at 1);
  the program ends when every process's `pc` is below 0.
- C6 **[agreed]** Line definitions are parameterised by process (C2); naming in C2c.
- C7 **[agreed]** Fairness per process: `\A k \in Procs : WF_vars(Proc(k))`.
- C8 **[agreed]** Each function's `py_checks`, `tla_checks` and `termination` apply to its
  own process(es); termination means every process finishes.
- C9 **[agreed]** Each line is one atomic step for concurrency too: a line like
  `counter += 1` on a shared variable is atomic in the spec, unlike real Python threads
  (accepted; listed in section 9). All lines that read and write shared variables in one
  step are listed in a single warning (section 11).
- C10 **[agreed]** The list names the OTHER processes: `(["peterson"], [6])` is two copies
  of `peterson`, `(["peterson", "peterson"], [6])` three; different functions list each
  other. The file joins the names in file order with `_`: `a_b.tla`,
  `peterson_peterson.tla`, `peterson_peterson_peterson.tla`.

Verified with TLC (Peterson, critical section on line 6):
- separate prefixed variables (`peterson1_i`, `peterson2_i`): correct order passes
  (116 states); swapped flag/turn fails with an 8-step counterexample;
- every local as a process-indexed function, one parameterised definition per line
  (`Line3(k)`), including a list-valued local: passes when `i` is bound to the process
  number (`i = [k \in Procs |-> k - 1]`, 435 states), fails for the swapped bug;
- in BOTH forms, letting each process choose `i` freely from its domain gives a false
  violation (both processes pick `i = 0`).

## 7. Collections: adding and removing (Claude's notes; no decision yet)

Verified with TLC. TLA+ values are immutable: every "mutation" is a new value assigned
to the primed variable.

| Operation | TLA+ |
|---|---|
| set add / remove | `s' = s \cup {v}` / `s' = s \ {v}` |
| list append / prepend | `xs' = Append(xs, v)` / `xs' = <<v>> \o xs` |
| list pop() / pop(0) | value `xs[Len(xs)]`, `xs' = SubSeq(xs, 1, Len(xs) - 1)` / value `Head(xs)`, `xs' = Tail(xs)` |
| list delete at Python index i | `xs' = SubSeq(xs, 1, i) \o SubSeq(xs, i + 2, Len(xs))` |
| list set at Python index i | `xs' = [xs EXCEPT ![i + 1] = v]` |
| dict: change an existing key | `d' = [d EXCEPT ![k] = v]` (does nothing if k is not a key) |
| dict: add a key | `d' = Put(d, k, v)` (D4.7) |
| dict: delete a key | `d' = Remove(d, k)` (D4.7) |

## 8. Facts established with TLC (v1.8.0)

- Record fields must be identifiers: `[")" |-> "("]` and `[0 |-> 1]` are parse errors.
- `[]` is not valid TLA+. The empty function is `[x \in {} |-> 0]`, equal to `<< >>`.
- `[0..len -> A]` is not a set of sequences (`Len` fails; `len = 0` gives one element).
- With `Next` made only of line definitions, every normal end (`pc < 0`) is reported as
  "Deadlock reached". A `Done` stuttering step avoids this.
- `<> (pc < 0)` is violated for every program without fairness; with `WF_vars(Next)` it
  holds for a terminating loop and is violated for an infinite loop.
- Comparing a character with a sequence is a TLC error in every combination tested:
  `"a" = <<"a">>`, `"" = << >>`, `<<"a">> = "a"`. So is `<<"a">> \o "b"` and
  `"a" = 1`. `"a" \o "b"` gives `"ab"` (a TLA+ string, not a sequence).
- `Put(<< >>, "a", 1)` works and gives `[a |-> 1]`.
- A dict literal can be written in standard TLA+ as
  `[k \in {")", "]"} |-> CASE k = ")" -> "(" [] k = "]" -> "["]`.
- Sets of sets grow fast: subsets of size 0..2 of a 4-element set already number 11.
- `Remove(D, k)` works: removing the last key gives `<< >>`, removing an absent key
  leaves the function unchanged. `Put` on an existing key overwrites it.
- `{1, 2} \ {3}` is `{1, 2}`: removing an absent element is silently fine in TLA+.
- `[3:5]` and `[:-1]` are not valid Python outside a subscript; `L[3:5]`, `slice(3, 5)`
  and `{3, 5}` are.
- Sequence-keyed functions and sets work: `PAIRS[<<")">>]`, `<<s[1]>> \in {<<"(">>}`.
- A single `PySlice(xs, hasA, a, hasB, b, k)` helper reproduces Python's `xs[a:b:k]` for
  every list of length 0-4, bounds -6..6 or omitted, steps -3..3 (5,880 cases, 0
  mismatches).
- `SubSeq` doesn't fail on out-of-range bounds, it silently gives other results:
  `SubSeq(<<1, 2>>, 0, 1)` is `<<1, 2>>`, but the matching Python slice `xs[-1:1]` is
  `[]`. `SubSeq(<<1, 2>>, 1, 5)` is `<<1, 2>>` (matches Python's clamping).
- The user's for-loop scheme (start at `start - step`, guard on `i + step`) leaves `i`
  at Python's final value only if the increment happens on the True branch alone:
  range(0, 3, 1) gives 2, range(5, 0, -2) gives 1. Incrementing on False too gives
  3 and -1.
- Integer division and modulo: `(-7) \div 2 = -4`, `(-7) % 2 = 1` and
  `7 \div (-2) = -4` match Python, but `7 % (-2)` is `-2` in TLC and `-1` in Python.
  `2^(-1)` is a TLC evaluation error (Python gives a float).
- TLA+ strings support the escapes `\n`, `\t`, `\"`, `\\`.
- Comparing values of different types is a TLC error even inside set membership:
  `3 \in {0, FALSE, << >>}` fails.
- `SortSeq(<<3, 1, 2>>, LAMBDA a, b : a < b)` works (TLC module).
- A recursive helper converts an int to a digit sequence: `Digits(120)` gives
  `<<"1", "2", "0">>`.

## 13. Decisions made during implementation

All **[agreed]** after the build (temporary decisions confirmed by the user).

**Naming of steps**
- I1 A line split by exceptions (S9 level 2) names its success path `Line<n>Normal`; the
  failure paths stay `Line<n>Except1`, `Line<n>Except2`, ...
- I2 The "no branch taken" step of an `if` without `else`, and of a `match` where no case
  matches, is `Line<n>Else` (as if an empty `else` were present).

**Evaluation and assignment**
- I3 Mutation and access of the same object (D6b.4) is an error only when the object is
  read, or mutated again, *after* being mutated on the same evaluation path. Reads before
  the mutation are allowed (`xs.append(len(xs))`, `stack.pop() != PAIRS[ch]`).
- I4 Tuple assignment targets see the new values of earlier targets, as in Python
  (`i, a[i] = 1, 2`). The chained form `i = a[i] = 0` stays an error (S3).
- I5 TLC silently ignores an out-of-range `EXCEPT`, so `xs[i] = v`, `del xs[i]` and
  `del d[k]` carry an `Assert` conjunct with Python's message
  (`IndexError: list assignment index out of range`, `KeyError`), making TLC stop with that
  message (D6b.5).

**Exceptions**
- I6 A `finally` block that can be left in more than one way (fall through, return,
  break, continue, exception caught further out) gets a hidden variable `finally<n>`
  (n = its header line) recording where to continue; its exit steps are named
  `...Exit1`, `...Exit2`. Exceptions that nothing catches are reported at the failing line
  without running the `finally` block.
- I7 `except ... as name` is rejected. A bare `raise` re-raises the handler's (first)
  exception class, or `Exception` inside a bare `except:`. An uncaught `raise` line has no
  step of its own (its `RaiseLine<n>` check fails first).

**Concurrency**
- I8 The process parameter in the generated spec is `self` (`Line3(self)`, `x[self]`,
  `\A self \in Procs : WF_vars(Proc(self))`), replacing `k` in C2/C7; `self` is reserved
  (a Python `self` becomes `py_self`). `pid` remains the Python-side parameter; in the
  spec it is a per-process variable with `pid = [self \in Procs |-> self]`.
- I9 `py_checks` and `tla_checks` of a concurrent function are wrapped in
  `\A self \in <its processes> : ...`; `tla_checks` may refer to `self` and `x[self]`.
- I10 When different functions share a spec, domain definitions and check names are
  prefixed with the function name (`reader_nValid`, `reader_PyCheck1`), each function has
  `<f>Procs`, and a process whose function lacks a variable holds `PyNone` in it.
  `Termination` covers the processes of the functions that request it.

**Numbering and structure**
- I11 `global` lines are numbered and are pass-like steps (D1.1 counts every code line).
- I12 Nested `def` lines are not numbered; a tagged nested function gets its own spec named
  after itself (`double.tla`).
- I13 Each `.tla` lists the line numbering at the top and puts the source line as a comment
  above each `Line<n>` definition. `CONSTANT PyNone` is emitted only when `PyNone` is used.
  A command `pytla lines FILE.py` prints the numbering.

**Extensions**
- I14 `py_checks` may call other tagged functions of the same file (lookup tables, S13),
  e.g. `("out == reference(xs)", (-9, -1))` to compare with a Python reference.
- I15 `list * n` / `str * n` repetition is supported.
- I16 `List`, `Tuple` and `Str` require `len=`. `Set` and `Dict` without `len` mean any size
  (every subset of the element domain / of the keys), which is finite.

**Further differences from Python (added to section 9 / the README)**
- I17 `dict.keys()` is a set; `dict.values()` and `dict.items()` follow a fixed but arbitrary
  key order, not insertion order.
- I18 Assigning to a `for` loop's index inside the loop changes where the loop continues.
- I19 `del d[k]` of a missing key reports `KeyError` without the key; `int(s)` accepts only
  digits with an optional leading `-`; `s.replace("", t)` returns `s` unchanged.
- I20 Inputs on which a called function raises are left out of its lookup table, so a call
  with such an input is a TLC evaluation error.

**Names and messages**
- I21 Any user name ending in `Valid`, `Table` or `Procs` gets the `py_` prefix, as do names
  starting with `_`.
- I22 Additional messages in the section 11 style:

| Case | Message |
|---|---|
| `pid` without a mutual exclusion check | `NameError: 'pid' is reserved by pytla for the process number of a mutual exclusion check; rename it in {function}.` |
| calling an untagged function | `TypeError: {name}() must be tagged with @tla to be called from a pytla function.` |
| mutual exclusion entries that don't match | `ValueError: mutual exclusion check on {a} lists {b}, but {b} has no matching entry; every listed function must list the others.` |
| `except ... as name` | `SyntaxError: 'except ... as name' is not supported by pytla; use 'except ...:' instead.` |
| slice assignment | `SyntaxError: slice assignment is not supported by pytla.` |
| set comprehension / generator expression | `SyntaxError: set comprehensions are not supported by pytla; use a C-style for-loop (for i in range(len(x))) instead.` (same for generator expressions) |
| `key=` without a lambda | `SyntaxError: key= is only supported by pytla with a lambda, e.g. key=lambda x: len(x).` |
| undecidable `isinstance` | `TypeError: the type of this value cannot be decided at translation time, so isinstance() is not supported by pytla here.` |
| `str()` of other types | `TypeError: str() is only supported by pytla for int, bool and str values.` |
| dict to list | `TypeError: conversion from a dict to a list is not supported by pytla; use sorted() instead.` |
| unknown name | `NameError: name '{x}' is not defined` (Python's) |
| other unsupported syntax | `SyntaxError: {thing} is not supported by pytla.` |

- I23 The excessive-states warning prints as two lines (warning, then the upper-bound note).
  The race warning for a single line reads `line 7 reads and writes shared variables in one
  step; real Python threads may interleave inside it.`
