"""Example programs for pytla.

    pytla lines examples/algorithms.py     # the line numbers checks refer to
    pytla check examples/algorithms.py     # translate and model check everything
"""
from pytla import Int, List, Str, tla

PAIRS = {")": "(", "]": "["}

flag = [False, False]
turn = 0


@tla(a=Int(0, 12), b=Int(0, 12), standard_checks=["termination"],
     py_checks=["a >= 0 and b >= 0"])
def gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a


@tla(xs=List(Int(1, 3), len=(0, 4)), standard_checks=["termination"])
def is_sorted(xs):
    for i in range(len(xs) - 1):
        if xs[i] > xs[i + 1]:
            return False
    return True


@tla(xs=List(Int(1, 3), len=(0, 4)), standard_checks=["termination"],
     py_checks=[("is_sorted(xs)", (-9, -1))])
def bubble_sort(xs):
    n = len(xs)
    swapped = True
    while swapped:
        swapped = False
        for i in range(n - 1):
            if xs[i] > xs[i + 1]:
                xs[i], xs[i + 1] = xs[i + 1], xs[i]
                swapped = True
        n -= 1
    return xs


@tla(xs=List(Int(1, 3), len=(0, 4)), standard_checks=["termination"],
     py_checks=[("is_sorted(xs)", (-9, -1))])
def selection_sort(xs):
    for i in range(len(xs)):
        smallest = i
        for j in range(i + 1, len(xs)):
            if xs[j] < xs[smallest]:
                smallest = j
        xs[i], xs[smallest] = xs[smallest], xs[i]
    return xs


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


@tla(xs=List(Int(1, 4), len=(0, 4)), target=Int(0, 5),
     filters=[r"\A i \in 1..(Len(xs) - 1) : xs[i] <= xs[i + 1]"],
     standard_checks=["termination"],
     py_checks=[("0 <= lo and lo <= hi and hi <= len(xs)", (1, 10))])
def binary_search(xs, target):
    lo = 0
    hi = len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        elif xs[mid] > target:
            hi = mid
        else:
            return mid
    return -1


@tla(standard_checks=[(["peterson"], [7]), "termination"])
def peterson(pid):
    global turn
    other = 1 - pid
    flag[pid] = True
    turn = other
    while flag[other] and turn == other:
        pass
    flag[pid] = False
