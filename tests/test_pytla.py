"""End-to-end tests: Python source -> pytla -> TLC."""
import re

import pytest

from conftest import needs_tlc
from pytla import Dict, Int, List, Set, Str, TagError, check_file, tla, translate_file


def tla_text(spec) -> str:
    with open(spec.tla_path) as f:
        return f.read()


# ---------------------------------------------------------------- 1. basic spec shape

@needs_tlc
def test_gcd_passes_and_has_expected_shape(program):
    path = program('''
        @tla(a=Int(0, 12), b=Int(0, 12), py_checks=["a >= 0 and b >= 0"],
             standard_checks=["termination"])
        def gcd(a, b):
            """Greatest common divisor."""
            while b != 0:
                a, b = b, a % b
            return a
    ''')
    [r] = check_file(path)
    assert r.ok, r.tlc.errors
    assert r.tlc.initial_states == 13 * 13
    text = tla_text(r.spec)
    for part in ["Line1True ==", "Line1False ==", "Line2 ==", "pc' = -1", "PyMod(a, b)",
                 "Done ==", "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Next)",
                 "Termination == <> (pc < 0)", "aValid == 0..12"]:
        assert part in text
    assert r.spec.properties == ["Termination"]


# ---------------------------------------------------------------- 2. strings, dicts, Cond paths

@needs_tlc
def test_balanced_brackets_splits_conditional_mutation(program):
    path = program('''
        PAIRS = {")": "(", "]": "["}

        @tla(s=Str("()[]x", len=(0, 4)), standard_checks=["termination"],
             py_checks=[("len(stack) <= len(s)", (1, 9))])
        def is_balanced(s):
            stack = []
            for i in range(len(s)):
                ch = s[i]
                if ch in "([":
                    stack.append(ch)
                elif ch in PAIRS:
                    if not stack or stack.pop() != PAIRS[ch]:
                        return False
            return not stack
    ''')
    [r] = check_file(path)
    assert r.ok, r.tlc.errors
    assert r.tlc.initial_states == 781
    text = tla_text(r.spec)
    assert "Line7 == Line7IfCond1 \\/ Line7IfCond2 \\/ Line7ElseCond2" in text
    assert 'PAIRS == [k \\in {<<")">>, <<"]">>} |-> CASE' in text
    assert "Line6" not in re.sub(r"\\\*.*", "", text)        # elif header: numbered, no step


# ---------------------------------------------------------------- 3. differential check, and a bug

SORTS = '''
    @tla(xs=List(Int(0, 3), len=(0, 3)))
    def reference(xs):
        return sorted(xs)

    @tla(xs=List(Int(0, 3), len=(0, 3)), py_checks=[("out == reference(xs)", (-9, -1))],
         standard_checks=["termination"])
    def insertion(xs):
        out = []
        for i in range(len(xs)):
            out.append(xs[i])
            j = len(out) - 1
            while j > 0 and out[j - 1] COMPARE out[j]:
                out[j - 1], out[j] = out[j], out[j - 1]
                j -= 1
        return out
'''


@needs_tlc
@pytest.mark.parametrize("compare, ok", [(">", True), (">=", True), ("<", False)])
def test_sort_against_python_reference(program, results_by_name, compare, ok):
    results = results_by_name(check_file(program(SORTS.replace("COMPARE", compare))))
    assert results["reference"].ok
    r = results["insertion"]
    assert r.ok == ok
    if not ok:
        assert r.violated == "PyCheck1"
    assert "referenceTable[<<xs>>]" in tla_text(r.spec)


# ---------------------------------------------------------------- 4. for-loops and arithmetic

@needs_tlc
def test_range_loops_and_arithmetic_match_python(program, results_by_name):
    path = program('''
        @tla(n=Int(-3, 3), k=Int([-2, -1, 1, 2]))
        def ref(n, k):
            total, last = 0, 99
            for i in range(n, -n, k):
                total += i
                last = i
            if k != 0:
                return [total, last, n // k, n % k, -n ** 2]

        @tla(n=Int(-3, 3), k=Int([-2, -1, 1, 2]),
             py_checks=[("[total, last, q, r, p] == ref(n, k)", (-9, -1))])
        def loops(n, k):
            total, last = 0, 99
            for i in range(n, -n, k):
                total += i
                last = i
            q, r, p = n // k, n % k, -n ** 2
    ''')
    results = results_by_name(check_file(path))
    assert results["loops"].ok, results["loops"].tlc.errors


# ---------------------------------------------------------------- 5. exceptions

@needs_tlc
def test_try_except_else_finally_match_python(program, results_by_name):
    body = '''
            log = []
            for i in range(2):
                try:
                    if k == 3:
                        raise ValueError("three")
                    log.append(xs[k])
                    if k == 0:
                        break
                except IndexError:
                    log.append(-1)
                    continue
                except Exception:
                    log.append(-2)
                    return log
                else:
                    log.append(7)
                finally:
                    log.append(9)
                log.append(5)
            return log
    '''
    path = program(f'''
        @tla(xs=List(Int(0, 2), len=(0, 3)), k=Int(-1, 3))
        def ref(xs, k):{body}

        @tla(xs=List(Int(0, 2), len=(0, 3)), k=Int(-1, 3),
             py_checks=[("log == ref(xs, k)", (-9, -1))], standard_checks=["termination"])
        def run(xs, k):{body}
    ''')
    results = results_by_name(check_file(path))
    r = results["run"]
    assert r.ok, r.tlc.errors
    text = tla_text(r.spec)
    assert "Except1" in text and "Normal" in text and "finally" in text


# ---------------------------------------------------------------- 6. failures found by TLC

@needs_tlc
def test_violations_are_reported(program, results_by_name):
    path = program('''
        @tla(n=Int(0, 3), standard_checks=["termination"])
        def forever(n):
            while n != 2:
                n = n * 1
            return n

        @tla(n=Int(0, 3))
        def raises(n):
            if n == 3:
                raise ValueError("n must be below 3")
            return n

        @tla(n=Int(0, 3))
        def asserts(n):
            m = n * 2
            assert m < 6, "m too big"
            return m

        @tla(xs=List(Int(0, 2), len=(0, 2)))
        def bad_store(xs):
            xs[1] = 5
    ''')
    results = results_by_name(check_file(path))
    assert results["forever"].violated == "Termination"
    assert results["raises"].violated == "RaiseLine2"
    assert "\\* ValueError: n must be below 3" in tla_text(results["raises"].spec)
    assert results["asserts"].violated == "AssertLine2"
    assert results["bad_store"].violated == "assert"
    assert any("IndexError: list assignment index out of range" in line
               for line in results["bad_store"].tlc.errors + results["bad_store"].tlc.trace)


# ---------------------------------------------------------------- 7. concurrency

PETERSON = '''
    flag = [False, False]
    turn = 0

    @tla(standard_checks=[(["peterson"], [7]), "termination"])
    def peterson(pid):
        global turn
        other = 1 - pid
        FIRST
        SECOND
        while flag[other] and turn == other:
            pass
        flag[pid] = False
'''


@needs_tlc
@pytest.mark.parametrize("first, second, ok", [
    ("flag[pid] = True", "turn = other", True),
    ("turn = other", "flag[pid] = True", False),
])
def test_peterson_mutual_exclusion(program, first, second, ok):
    [r] = check_file(program(PETERSON.replace("FIRST", first).replace("SECOND", second)))
    assert r.spec.name == "peterson_peterson"
    assert r.ok == ok
    if not ok:
        assert r.violated == "MutualExclusion"
    text = tla_text(r.spec)
    assert "Line3(self) ==" in text and "pid = [self \\in Procs |-> self]" in text


# ---------------------------------------------------------------- 8. domains

@needs_tlc
def test_domain_definitions_and_counts(program):
    path = program('''
        @tla(ws=Set(Str("ab", len=(0, 2)), len=(0, 3)), xs=List(Int([1, 4]), len=(0, 4)),
             d=Dict(keys=Int(0, 2), values=Bool(), len=(1, 2)), py_checks=["len(ws) <= 3"])
        def shapes(ws, xs, d):
            return len(ws)
    ''')
    [r] = check_file(path)
    expected = (Set(Str("ab", len=(0, 2)), len=(0, 3)).size()
                * List(Int([1, 4]), len=(0, 4)).size()
                * Dict(keys=Int(0, 2), values=Int([0, 1]), len=(1, 2)).size())
    assert r.ok and r.tlc.initial_states == expected
    text = tla_text(r.spec)
    for line in ["wsValValValid == {\"a\", \"b\"}", "wsValLenValid == 0..2", "wsLenValid == 0..3",
                 "xsValValid == {1, 4}", "xsLenValid == 0..4",
                 "xsValid == UNION {[1..n -> xsValValid] : n \\in xsLenValid}",
                 "dKeyValid == 0..2", "dLenValid == 1..2", "d \\in dValid"]:
        assert line in text


# ---------------------------------------------------------------- 9. translation errors

@pytest.mark.parametrize("body, message", [
    ("x = 1.5", "TypeError: float values are not supported by pytla; use integers."),
    ("x = 1; y = 2", "SyntaxError: semicolons are not supported by pytla"),
    ("ys = [v for v in xs]", "SyntaxError: list comprehensions are not supported by pytla"),
    ("for v in xs:\n        pass", "SyntaxError: only 'for i in range(...)' loops"),
    ("for i in range(0, 3, 0):\n        pass", "ValueError: range() arg 3 must not be zero"),
    ("y = xs.pop() + xs[0]", "SyntaxError: in-line mutation and access of the same object"),
    ("i = xs[i] = 0", "SyntaxError: chained assignment where an indexed target"),
    ("y = n if n else 2", "SyntaxError: conditional expressions are not supported"),
    ("y = n & 1", "TypeError: bitwise operators on integers are not supported by pytla."),
    ("for i, v in enumerate(xs):\n        pass", "TypeError: enumerate() is not supported by pytla"),
    ("y = n == 'a'", "TypeError: comparison between int and str is not supported by pytla."),
    ("py_x = 1", "NameError: names starting with 'py_' are reserved by pytla; rename 'py_x'."),
    ("y = helper(n)", "TypeError: helper() must be tagged with @tla"),
    ("y = f(n - 1, xs)", "RecursionError: recursive calls are not supported by pytla."),
])
def test_translation_errors(tmp_path, body, message):
    path = tmp_path / "prog.py"
    path.write_text(
        "from pytla import tla, Int, List\n\n"
        "def helper(v):\n    return v\n\n"
        "@tla(n=Int(0, 2), xs=List(Int(0, 2), len=(0, 2)), py_checks=['n >= 0'])\n"
        f"def f(n, xs):\n    {body}\n")
    [spec] = translate_file(str(path))
    assert spec.error is not None
    assert message in str(spec.error)


def test_tag_errors():
    with pytest.raises(TagError, match=r"TypeError: @tla on f: no domain given for parameter 'b'\."):
        @tla(a=Int(0, 1))
        def f(a, b):
            return a
    with pytest.raises(TagError, match="'pid' is reserved by pytla"):
        @tla()
        def g(pid):
            return pid


# ---------------------------------------------------------------- 10. warnings

def test_warnings(program):
    path = program('''
        @tla(n=Int(0, 2), xs=List(Int(0, 2), len=(0, 2)))
        def f(n, xs):
            ys = xs
            s = {1, 2}
            s.remove(n)
            m = n / 2
            same = xs == (1, 2)
    ''')
    [spec] = translate_file(path)
    assert spec.ok
    assert set(spec.warnings) == {
        "aliasing is not supported by pytla; ys will not be modified if xs is modified.",
        "set.remove() is translated like discard(): removing an absent element will not raise KeyError.",
        "float division is not supported by pytla; '/' will be treated as integer division ('//') instead.",
        "comparison between a list and a tuple is treated as a comparison between two lists by "
        "pytla; [1] == (1,) will be True, unlike in Python.",
        "no invariant listed; consider adding some in py_checks or tla_checks.",
    }


# ---------------------------------------------------------------- 11. strings and collections

@needs_tlc
def test_string_and_collection_methods_match_python(program, results_by_name):
    body = '''
            r = [s.upper(), s.strip(), s.split(), s.replace("a", "xy"), s.find("b"),
                 s.startswith("a"), s.endswith("b "), s.count("a"), "-".join(s.split()),
                 f"{len(s)}:{s}!", str(-len(s)), s[::-1], s[1:], s < "b", sorted(s, reverse=True)]
            t = set(s)
            t.discard(" ")
            d = {}
            for i in range(len(s)):
                d[s[i]] = d.get(s[i], 0) + 1
            r.append(len(t))
            r.append(sorted(d.keys()))
            r.append(max([0, len(s), 1], key=lambda v: -v))
            match len(s):
                case 0:
                    r.append(100)
                case 1 | 2:
                    r.append(200)
                case x if x > 2:
                    r.append(x)
            return r
    '''
    path = program(f'''
        @tla(s=Str("ab ", len=(0, 3)))
        def ref(s):{body}

        @tla(s=Str("ab ", len=(0, 3)), py_checks=[("r == ref(s)", (-9, -1))])
        def run(s):{body}
    ''')
    results = results_by_name(check_file(path))
    assert results["run"].ok, results["run"].tlc.errors
