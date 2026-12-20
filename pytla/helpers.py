"""TLA+ operators that reproduce Python behaviour, emitted only when a spec uses them."""
from __future__ import annotations

from .types import T
from .values import char_literal

# name -> (definition, dependencies).  Definitions starting with RECURSIVE declare it.
STATIC: dict[str, tuple[str, tuple[str, ...]]] = {
    "Put": ("Put(f, key, val) == [k \\in (DOMAIN f) \\cup {key} |-> IF k = key THEN val ELSE f[k]]", ()),
    "Remove": ("Remove(f, key) == [k \\in (DOMAIN f) \\ {key} |-> f[k]]", ()),
    "PyContains": ("PyContains(s, x) == \\E k \\in 0..(Len(s) - Len(x)) : SubSeq(s, k + 1, k + Len(x)) = x", ()),
    "PyMod": ("PyMod(a, b) == a - b * (a \\div b)", ()),
    "PySlice": ("""PySlice(xs, hasA, a, hasB, b, k) ==
    LET n == Len(xs)
        lo == IF k > 0
                THEN IF ~hasA THEN 0 ELSE IF a < 0 THEN (IF a + n < 0 THEN 0 ELSE a + n)
                     ELSE IF a > n THEN n ELSE a
                ELSE IF ~hasA THEN n - 1 ELSE IF a < 0 THEN (IF a + n < 0 THEN -1 ELSE a + n)
                     ELSE IF a >= n THEN n - 1 ELSE a
        hi == IF k > 0
                THEN IF ~hasB THEN n ELSE IF b < 0 THEN (IF b + n < 0 THEN 0 ELSE b + n)
                     ELSE IF b > n THEN n ELSE b
                ELSE IF ~hasB THEN -1 ELSE IF b < 0 THEN (IF b + n < 0 THEN -1 ELSE b + n)
                     ELSE IF b >= n THEN n - 1 ELSE b
        m == IF k > 0 THEN (IF hi > lo THEN (hi - lo + k - 1) \\div k ELSE 0)
                      ELSE (IF lo > hi THEN (lo - hi - k - 1) \\div (-k) ELSE 0)
    IN [j \\in 1..m |-> xs[lo + (j - 1) * k + 1]]""", ()),
    "PyElems": ("PyElems(s) == {s[i] : i \\in DOMAIN s}", ()),
    "PyChars": ("PyChars(s) == [i \\in DOMAIN s |-> <<s[i]>>]", ()),
    "PyReversed": ("PyReversed(s) == [i \\in 1..Len(s) |-> s[Len(s) - i + 1]]", ()),
    "PyAbs": ("PyAbs(x) == IF x < 0 THEN -x ELSE x", ()),
    "PySum": ("RECURSIVE PySum(_)\nPySum(s) == IF s = << >> THEN 0 ELSE Head(s) + PySum(Tail(s))", ()),
    "PySetSum": ("RECURSIVE PySetSum(_)\nPySetSum(S) == IF S = {} THEN 0 ELSE LET x == CHOOSE x \\in S : TRUE IN x + PySetSum(S \\ {x})", ()),
    "PySetToSeq": ("RECURSIVE PySetToSeq(_)\nPySetToSeq(S) == IF S = {} THEN << >> ELSE LET x == CHOOSE x \\in S : TRUE IN <<x>> \\o PySetToSeq(S \\ {x})", ()),
    "PyMin": ("PyMin(S) == CHOOSE m \\in S : \\A y \\in S : m <= y", ()),
    "PyMax": ("PyMax(S) == CHOOSE m \\in S : \\A y \\in S : y <= m", ()),
    "PyRepeat": ("PyRepeat(s, n) == [i \\in 1..(Len(s) * (IF n < 0 THEN 0 ELSE n)) |-> s[((i - 1) % Len(s)) + 1]]", ()),
    "PyIndex": ("PyIndex(s, x) == CHOOSE i \\in 0..(Len(s) - 1) : s[i + 1] = x /\\ \\A j \\in 0..(i - 1) : s[j + 1] # x", ()),
    "PyCount": ("PyCount(s, x) == Cardinality({i \\in DOMAIN s : s[i] = x})", ()),
    "PyDict": ("PyDict(ps) == [k \\in {ps[i][1] : i \\in DOMAIN ps} |->\n"
               "    ps[CHOOSE i \\in DOMAIN ps : ps[i][1] = k /\\ \\A j \\in DOMAIN ps : j > i => ps[j][1] # k][2]]", ()),
    "PyMerge": ("PyMerge(d, e) == [k \\in (DOMAIN d) \\cup (DOMAIN e) |-> IF k \\in DOMAIN e THEN e[k] ELSE d[k]]", ()),
    "PyValues": ("PyValues(d) == LET ks == PySetToSeq(DOMAIN d) IN [i \\in DOMAIN ks |-> d[ks[i]]]", ("PySetToSeq",)),
    "PyItems": ("PyItems(d) == LET ks == PySetToSeq(DOMAIN d) IN [i \\in DOMAIN ks |-> <<ks[i], d[ks[i]]>>]", ("PySetToSeq",)),
    "PyDigitChars": ('PyDigitChars == <<"0", "1", "2", "3", "4", "5", "6", "7", "8", "9">>', ()),
    "PyDigits": ("RECURSIVE PyDigits(_)\nPyDigits(n) == (IF n >= 10 THEN PyDigits(n \\div 10) ELSE << >>) \\o <<PyDigitChars[(n % 10) + 1]>>", ("PyDigitChars",)),
    "PyStr": ('PyStr(n) == IF n < 0 THEN <<"-">> \\o PyDigits(-n) ELSE PyDigits(n)', ("PyDigits",)),
    "PyDigit": ("PyDigit(c) == CHOOSE d \\in 0..9 : PyDigitChars[d + 1] = c", ("PyDigitChars",)),
    "PyNat": ("RECURSIVE PyNat(_)\nPyNat(s) == IF Len(s) = 1 THEN PyDigit(s[1]) ELSE 10 * PyNat(SubSeq(s, 1, Len(s) - 1)) + PyDigit(s[Len(s)])", ("PyDigit",)),
    "PyInt": ('PyInt(s) == IF s # << >> /\\ s[1] = "-" THEN -PyNat(Tail(s)) ELSE PyNat(s)', ("PyNat",)),
    "PyIsInt": ('PyIsInt(s) == LET t == IF s # << >> /\\ s[1] = "-" THEN Tail(s) ELSE s\n'
                "              IN t # << >> /\\ \\A i \\in DOMAIN t : \\E d \\in 1..10 : PyDigitChars[d] = t[i]", ("PyDigitChars",)),
    "PyBoolStr": ('PyBoolStr(b) == IF b THEN <<"T", "r", "u", "e">> ELSE <<"F", "a", "l", "s", "e">>', ()),
    "PyWhitespace": ('PyWhitespace == {" ", "\\t", "\\n", "\\r", "\\f"}', ()),
    "PyLStrip": ("RECURSIVE PyLStrip(_, _)\nPyLStrip(s, W) == IF s # << >> /\\ s[1] \\in W THEN PyLStrip(Tail(s), W) ELSE s", ()),
    "PyRStrip": ("RECURSIVE PyRStrip(_, _)\nPyRStrip(s, W) == IF s # << >> /\\ s[Len(s)] \\in W THEN PyRStrip(SubSeq(s, 1, Len(s) - 1), W) ELSE s", ()),
    "PyStrip": ("PyStrip(s, W) == PyRStrip(PyLStrip(s, W), W)", ("PyLStrip", "PyRStrip")),
    "PyFind": ("PyFind(s, x) == IF PyContains(s, x)\n"
               "                THEN CHOOSE k \\in 0..(Len(s) - Len(x)) : SubSeq(s, k + 1, k + Len(x)) = x\n"
               "                       /\\ \\A j \\in 0..(k - 1) : SubSeq(s, j + 1, j + Len(x)) # x\n"
               "                ELSE -1", ("PyContains",)),
    "PySplit": ("RECURSIVE PySplit(_, _)\n"
                'PySplit(s, sep) == IF sep = << >> THEN Assert(FALSE, "ValueError: empty separator")\n'
                "                   ELSE IF PyContains(s, sep)\n"
                "                   THEN <<SubSeq(s, 1, PyFind(s, sep))>> \\o PySplit(SubSeq(s, PyFind(s, sep) + Len(sep) + 1, Len(s)), sep)\n"
                "                   ELSE <<s>>", ("PyContains", "PyFind")),
    "PySplitWs": ("RECURSIVE PySplitWs(_)\n"
                  "PySplitWs(s) == LET t == PyLStrip(s, PyWhitespace)\n"
                  "                IN IF t = << >> THEN << >>\n"
                  "                   ELSE LET k == CHOOSE k \\in 1..(Len(t) + 1) : (k > Len(t) \\/ t[k] \\in PyWhitespace)\n"
                  "                                      /\\ \\A j \\in 1..(k - 1) : t[j] \\notin PyWhitespace\n"
                  "                        IN <<SubSeq(t, 1, k - 1)>> \\o PySplitWs(SubSeq(t, k, Len(t)))", ("PyLStrip", "PyWhitespace")),
    "PyJoin": ("RECURSIVE PyJoin(_, _)\nPyJoin(sep, xs) == IF xs = << >> THEN << >> ELSE IF Len(xs) = 1 THEN xs[1] ELSE xs[1] \\o sep \\o PyJoin(sep, Tail(xs))", ()),
    "PyReplace": ("RECURSIVE PyReplace(_, _, _)\n"
                  "PyReplace(s, old, new) == IF old = << >> \\/ ~PyContains(s, old) THEN s\n"
                  "                          ELSE SubSeq(s, 1, PyFind(s, old)) \\o new \\o PyReplace(SubSeq(s, PyFind(s, old) + Len(old) + 1, Len(s)), old, new)",
                  ("PyContains", "PyFind")),
    "PyStartsWith": ("PyStartsWith(s, p) == Len(p) <= Len(s) /\\ SubSeq(s, 1, Len(p)) = p", ()),
    "PyEndsWith": ("PyEndsWith(s, p) == Len(p) <= Len(s) /\\ SubSeq(s, Len(s) - Len(p) + 1, Len(s)) = p", ()),
    "PyStrCount": ("RECURSIVE PyStrCount(_, _)\n"
                   "PyStrCount(s, x) == IF x = << >> THEN Len(s) + 1\n"
                   "                    ELSE IF PyContains(s, x) THEN 1 + PyStrCount(SubSeq(s, PyFind(s, x) + Len(x) + 1, Len(s)), x)\n"
                   "                    ELSE 0", ("PyContains", "PyFind")),
}

TABLE_HELPERS = {"PyOrd", "PyChr", "PyUpperChar", "PyLowerChar", "PyUpper", "PyLower"}


def type_sig(t: T) -> str:
    if t.kind in ("list", "tuple"):
        return "Seq" + type_sig(t.element())
    if t.kind == "set":
        return "Set" + type_sig(t.elem or T("unknown"))
    return {"int": "Int", "bool": "Bool", "str": "Str", "dict": "Dict"}.get(t.kind, "Any")


class Library:
    """The helper operators one module needs, in an order TLA+ accepts."""

    def __init__(self):
        self.used: list[str] = []
        self.dynamic: dict[str, tuple[str, tuple[str, ...]]] = {}
        self.chars: set[str] = set()
        self.table_users: set[str] = set()

    def use(self, name: str) -> str:
        if name in TABLE_HELPERS:
            self.table_users.add(name)
            if name in ("PyUpper", "PyLower"):
                self.use(name + "Char")
        elif name not in self.used:
            definition, deps = self.dynamic.get(name) or STATIC[name]
            for d in deps:
                self.use(d)
            self.used.append(name)
        return name

    def define(self, name: str, text: str, deps: tuple[str, ...] = ()) -> str:
        if name not in self.dynamic:
            self.dynamic[name] = (text, deps)
        return self.use(name)

    # ---- ordering
    def less(self, t: T, a: str, b: str) -> str:
        """Python's `a < b` for values of type t."""
        if t.kind == "bool":
            return f"(~{a} /\\ {b})"
        if t.kind == "set":
            return f"{a} \\subset {b}"
        if t.kind == "str":
            self.use("PyOrd")
            name = "PyLessStr"
            self.define(name, "RECURSIVE PyLessStr(_, _)\n"
                        "PyLessStr(a, b) == IF a = << >> THEN b # << >> ELSE IF b = << >> THEN FALSE\n"
                        "                   ELSE IF a[1] = b[1] THEN PyLessStr(Tail(a), Tail(b))\n"
                        "                   ELSE PyOrd[a[1]] < PyOrd[b[1]]")
            return f"{name}({a}, {b})"
        if t.kind in ("list", "tuple"):
            elem = t.element()
            name = "PyLess" + type_sig(t)
            if name not in self.dynamic:
                inner = self.less(elem, "a[1]", "b[1]")
                deps = tuple(n for n in list(self.dynamic) if f"{n}(" in inner)
                self.define(name, f"RECURSIVE {name}(_, _)\n"
                            f"{name}(a, b) == IF a = << >> THEN b # << >> ELSE IF b = << >> THEN FALSE\n"
                            f"{' ' * len(name)}       ELSE IF a[1] = b[1] THEN {name}(Tail(a), Tail(b))\n"
                            f"{' ' * len(name)}       ELSE {inner}", deps)
            else:
                self.use(name)
            return f"{name}({a}, {b})"
        return f"{a} < {b}"

    # ---- rendering
    def _char_tables(self) -> list[str]:
        out = []
        users = self.table_users
        chars = set(self.chars)
        if "PyUpperChar" in users or "PyLowerChar" in users:
            chars |= {c.upper() for c in chars} | {c.lower() for c in chars}
        chars = sorted(c for c in chars if len(c) == 1)
        if "PyOrd" in users or "PyChr" in users:
            if not chars:
                chars = ["a"]
            keys = "{" + ", ".join(char_literal(c) for c in chars) + "}"
            arms = " [] ".join(f"c = {char_literal(c)} -> {ord(c)}" for c in chars)
            body = arms if len(chars) > 1 else str(ord(chars[0]))
            out.append(f"PyOrd == [c \\in {keys} |-> {'CASE ' if len(chars) > 1 else ''}{body}]")
            codes = "{" + ", ".join(str(ord(c)) for c in chars) + "}"
            arms = " [] ".join(f"n = {ord(c)} -> {char_literal(c)}" for c in chars)
            body = arms if len(chars) > 1 else char_literal(chars[0])
            out.append(f"PyChr == [n \\in {codes} |-> {'CASE ' if len(chars) > 1 else ''}{body}]")
        for name, conv in (("PyUpperChar", str.upper), ("PyLowerChar", str.lower)):
            if name in users:
                pairs = [(c, conv(c)) for c in chars if conv(c) != c and len(conv(c)) == 1]
                if pairs:
                    arms = " [] ".join(f"c = {char_literal(a)} -> {char_literal(b)}" for a, b in pairs)
                    out.append(f"{name}(c) == CASE {arms} [] OTHER -> c")
                else:
                    out.append(f"{name}(c) == c")
        for name in ("PyUpper", "PyLower"):
            if name in users:
                out.append(f"{name}(s) == [i \\in DOMAIN s |-> {name}Char(s[i])]")
        return out

    def render(self) -> list[str]:
        blocks = self._char_tables()
        for name in self.used:
            definition, _ = self.dynamic.get(name) or STATIC[name]
            blocks.append(definition)
        return blocks
