"""Ordinary Python is followed: names, lists, `if`, loops and functions get places and steps, and the copy does the same as the author's code."""
import collections
import functools
import inspect
import linecache
import math
import re
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

import behaviorgrad as bg
from behaviorgrad import steps
from behaviorgrad.calculation import compiled
from behaviorgrad.programs.natural import VERSIONS

R, C, F = bg.Real(-5, 5), bg.Count(-5, 5), bg.Flag()
six = bg.Many(R, 6)
natural = sys.modules[__name__]
EASY, WAYS = [], []  # programs that become one way through the code, and programs that keep several. All have to stay right


def easy(f):
    EASY.append(bg.rule(f))
    return EASY[-1]


def ways(f):
    WAYS.append(bg.rule(f))
    return WAYS[-1]


# `if` in all its forms

@easy
def both_sides(x: R, y: R):
    if x > y:
        a, b = x, 1
    else:
        a, b = y, 2
    return a * b


@easy
def many_sides(x: R):
    if x < -2:
        y = 1
    elif x < 0:
        y = x
    elif x < 3:
        y = 2 * x
    else:
        y = 7
    return y


@easy
def inside_each_other(x: R, y: R):
    n = 0
    if x > 0:
        n += 1
        if y > 0:
            n += 2
        else:
            n -= x
    return n


@easy
def in_one_line(x: R, y: R): return (x if x > y else y) + (1 if x > 0 and not y > 0 else 2)
@easy
def chain(x: R, y: R): return 1 if -1 < x < y else 0


@easy
def logic(x: R, y: R, z: R):
    n = 3 if (x > 0 or y > 0) and not (z > 0 and x < 2) else 1
    return n + (x > y)


@easy
def flags(closed: F, x: R):
    late = x > 2
    if closed or late:
        x = x + 1
    return x if not closed else 2 * x


@easy
def remembered(xs: six):
    """An answer that is kept and used later"""
    found, n = False, 0
    for x in xs:
        if found and x < 0:
            n += 1
        found = found or x > 3
    return n


@easy
def a_number_as_an_answer(x: C):
    return 1 if x else 0


# continue, break, return

@easy
def skip_some(xs: six):
    total = 0
    for x in xs:
        if x < 0:
            continue
        total += x
    return total


@easy
def skip_deep(xs: six):
    """`continue` inside an `if` also skips what comes after that `if`"""
    total = 0
    for x in xs:
        if x > 0:
            if x > 3:
                continue
            total += x
        total += 1
    return total


@easy
def skip_twice(xs: six):
    total = 0
    for i, x in enumerate(xs):
        if i == 2:
            continue
        if x < 0:
            total -= 1
        elif x < 1:
            total += 5
            continue
        total += x
    return total


@ways
def stop_early(xs: six):
    total = 0
    for x in xs:
        if x > 3:
            break
        total += x
    else:
        total += 100
    return total


@ways
def return_early(x: R, y: R):
    if x < 0:
        return y
    if y < 0:
        return x
    return x * y


@ways
def loop_until(x: bg.Real(0, 40)):
    n = 0
    while x > 1 and n < 8:
        x /= 2
        n += 1
    return x + n


@ways
def loop_on_one_side(x: bg.Real(-9, 40)):
    """The loop would never end for the inputs that do not take this side"""
    n = 0
    if x > 0:
        while x < 100 and n < 20:
            x *= 2
            n += 1
    return n


# names

@easy
def swap(xs: six):
    a, b = 0, 1
    for x in xs:
        a, b = b, a + x
    return a - b


@easy
def chained(x: R, y: R):
    a = b = min(x, y)
    a += 1
    return a * b


@easy
def old_value(xs: six):
    best = 0
    for x in xs:
        old = best
        best = max(best, x)
        best = best + old * .1
    return best


@easy
def names_used_twice(xs: six):
    """i and t are used up before they are read again"""
    out = 0
    for x in xs:
        if x > 0:
            t = 0
            for i in range(3):
                t += i * x
            out += t
        for i in range(2):
            out += i
    return out


@easy
def tuples(xs: six):
    best = (0, 0)
    for i, x in enumerate(xs):
        if x > best[0]:
            best = (x, i)
    return best[0] + 10 * best[1]


@easy
def unpacking(a: bg.Many(R, 3)):
    x, (y, z) = a[0], a[1:]
    x, y = max(y, z), min(x, z)
    return x - 2 * y


# lists and dicts

@easy
def grid(a: bg.Many(C, 3), b: bg.Many(C, 3)):
    """The fewest changes that turn one row into the other"""
    d = [[0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            if i == 0 or j == 0:
                d[i][j] = i + j
            elif a[i - 1] == b[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    return d[3][3]


@easy
def longer_on_both_sides(xs: six):
    out = [0]
    for x in xs:
        if x > 0:
            out.append(out[-1] + x)
        else:
            out.append(out[-1])
    return sum(out)


@ways
def longer_on_one_side(xs: bg.Many(R, 4)):
    out = []
    for x in xs:
        if x > 0:
            out.append(x)
    return sum(out) + 10 * len(out)


@easy
def queue(xs: six):
    """Every number moves up"""
    q = [0, 0, 0]
    out = 0
    for x in xs:
        q.append(x)
        out = max(out, q.pop(0) + x)
    q.insert(1, out)
    q.reverse()
    return q[0] - q[2]


@easy
def slices(xs: six):
    q = list(xs)
    q[1:3] = [q[2] + 1, q[1]]
    q[-1] += max(q[0], 0)
    del q[0]
    return q[0] - 2 * q[1] + 3 * q[-1]


@easy
def over_the_input(xs: six):
    for i in range(1, 6):
        xs[i] += max(xs[i - 1], 0)
    return xs[5]


@ways
def one_list_two_names(xs: six):
    """What is written under one name is there under the other"""
    a = [0, 0]
    b = a
    for x in xs:
        a[0] = max(a[0], x)
    return b[0]


@easy
def taken_over(xs: six):
    row = [0, 1, 2]
    for x in xs:
        new = [0, 0, 0]
        for j in range(3):
            new[j] = max(row[j], row[j - 1] + x)
        row = new
    return row[2]


@easy
def one_side_has_a_new_list(xs: six):
    """The other side changes the old one"""
    row = [0, xs[1], 2]
    for x in xs[2:]:
        if x > 2:
            row = [x, 1, row[0]]
        elif x > 0:
            row[2] = row[1] - x
            row[0] += 1
    return row[0] + 2 * row[1] - row[2]


@ways
def one_side_has_a_longer_new_list(xs: six):
    row = [xs[0]]
    if xs[1] > 0:
        row = [1, xs[2]]
    else:
        row.append(xs[3])
    return row[0] - row[1] * len(row)


@easy
def counted(xs: six):
    n = collections.defaultdict(int)
    for i, x in enumerate(xs):
        if x > 0:
            n[i % 2] += 1
        else:
            n["none"] += x
    return n[0] + 10 * n[1] + n["none"]


@ways
def counted_and_listed(xs: bg.Many(R, 3)):
    """Which keys there are depends on the inputs"""
    n = collections.defaultdict(int)
    for x in xs:
        if x > 0:
            n["up"] += x
        else:
            n["down"] += x
    return sum(n.values()) + 10 * len(n)


@easy
def table_in_an_if(xs: six):
    best = bg.table({0: 0})
    for i, x in enumerate(xs):
        if x > 0:
            best[i + 1] = best[i] + x
        else:
            best[i + 1] = best[i] - 1
    return best[6]


@easy
def table_from_the_inputs(xs: six):
    row = bg.table({(0, i): x for i, x in enumerate(xs)})
    for i in range(1, 6):
        row[0, i] = max(row[0, i - 1], row[0, i])
    return row[0, 5]


@easy
def one_side_changes_a_list(xs: six):
    first, second = [9, 9], 9
    for i, x in enumerate(xs):
        if x < first[i % 2]:
            second = first[0]
            first[i % 2] = x
    return first[0] + 2 * first[1] + second


# infinity

@easy
def smallest(xs: six):
    best = math.inf
    for x in xs:
        if x < best:
            best = x
    return best


@easy
def reachable(xs: six):
    first = [0] + [float("inf")] * 3
    for j in range(1, 4):
        for i in range(j):
            first[j] = min(first[j], first[i] + abs(xs[i + j]))
    return first[3]


# functions

@easy
def helper(xs: six):
    def far(a, b):
        d = a - b
        if d < 0:
            d = -d
        return d
    return max(far(xs[i], xs[i + 1]) for i in range(5))


@easy
def calls_itself(a: bg.Many(C, 3), b: bg.Many(C, 3)):
    @functools.lru_cache(None)
    def fewest(i, j):
        if i < 0 or j < 0:
            return i + j + 2
        same = a[i] == b[j]
        return min(fewest(i - 1, j) + 1, fewest(i, j - 1) + 1, fewest(i - 1, j - 1) + (0 if same else 1))
    return fewest(2, 2)


@easy
def two_results(xs: six):
    def ends(i):
        if i == 0:
            return xs[0], xs[0]
        low, high = ends(i - 1)
        return min(low, xs[i]), max(high, xs[i])
    low, high = ends(5)
    return high - low


# min and max

@easy
def extremes(xs: six):
    a = max(x * x for x in xs if x is not None)
    b = min([abs(x - 1) for x in xs])
    c = max(xs) + min(xs[0], xs[1], 0)
    d = max((x for x in xs[:0]), default=3)
    return a + b + c + d


@easy
def with_bg(xs: six): return bg.min(xs[i] + xs[j] for i in range(3) for j in range(i + 1, 4)) + bg.abs(xs[5])


@ways
def by_a_key(xs: bg.Many(R, 3)): return max(range(3), key=lambda i: xs[i])


# What cannot be copied runs as it is

@ways
def global_names(x: R):
    try:
        y = 1 if x > 0 else 2
    finally:
        pass
    return y


@ways
def a_number_or_another(x: C):
    y = x or 7
    return y + 1


@ways
def fails_on_the_other_side(xs: bg.Many(R, 3), n: bg.Count(0, 3)):
    """xs[3] does not exist, but nobody asks for it if n is 3"""
    out = 0
    for i in range(4):
        if n > i:
            out += xs[i]
    return out


# What cannot become one step is named with its line and the reason

twelve = bg.Many(R, 12)


@bg.rule
def leaves(xs: twelve):
    n = 0
    for i in range(0, 12, 2):
        for x in xs[i:i + 2]:
            if x > 3:  # here
                break
            n += x * x
    return n


@bg.rule
def gets_longer(xs: twelve):
    out = []
    for x in xs:
        if x > 0:  # here
            out.append(x)
    return sum(out)


@bg.rule
def not_followed(xs: twelve):
    n = 0
    try:  # here
        for x in xs:
            if x > 0:
                n += x
    finally:
        pass
    return n


# and this is what the guide says to write instead

@easy
def leaves_by_name(xs: twelve):
    n, done = 0, False
    for x in xs:
        done = done or x > 3
        if not done:
            n += x * x
    return n


@easy
def always_as_long(xs: twelve):
    out = []
    for x in xs:
        out.append(x if x > 0 else 0)
    return sum(out)


@easy
def a_copy(xs: twelve):
    a = [0, 0]
    b = list(a)
    for x in xs:
        a[0] = max(a[0], x)
        b[1] = min(b[1], x)
    return a[0] - b[1] + b[0]


# Functions beside the rule

def clip(u, most=3):
    if u > most:
        return most
    if u < -most:
        return -most
    return u


def fee(x, y):
    if x > y:
        z = x - y
        if z > 2:
            return z * 2
    elif x < 0:
        return 1
    return x + y


def power(n, x):
    if n == 0:
        return 1
    return max(x, power(n - 1, x) * .5)


def lift_up(row, k, by):
    if row[k] < by:
        row[k] = row[k] + by


def with_a_file(u):
    try:  # here
        return max(u, 1)
    except ValueError:
        return 0


@easy
def helper_on_all(xs: six): return sum(clip(x) for x in xs) + clip(xs[0], 1)
@easy
def helper_by_its_module(x: R, y: R): return natural.clip(x) * 2 + natural.clip(y)
@easy
def helper_calls_itself(x: R): return power(4, x)


@easy
def helper_twice_in_a_line(xs: six): return max(clip(xs[0] - xs[1]), clip(clip(xs[2] + xs[3]) - clip(xs[4] - xs[5]))) - min(clip(x - 1) for x in xs)


@easy
def helper_in_a_loop(xs: six):
    total = 0
    for a, b in zip(xs, xs[1:]):
        total += fee(a, b)
    return total


@easy
def helper_twice_on_one_side(xs: six):
    a = 0
    if xs[0] > 0:
        a = clip(xs[1] - xs[2]) - xs[3]
        if xs[4] > 0:
            a = a - clip(xs[3] + xs[4])
    return a


@easy
def helper_changes_a_list(xs: six):
    row = list(xs)
    for k in range(6):
        lift_up(row, k, 1)
    return row[0] * row[1] + row[5]


def made_with(most):
    def cut(u):
        return most if u > most else u

    @easy
    def helper_from_around(x: R, y: R): return cut(x) + cut(y - x)


made_with(2)


@easy
def returns_in_the_rule(x: R, y: R):
    if x > 3:
        return y
    if y > 3:
        return x
    return x * y


@bg.rule
def helper_not_followed(xs: twelve): return sum(with_a_file(x) for x in xs)


@bg.rule
def sorts(xs: twelve):
    return sorted(xs)[5]  # here


@pytest.mark.parametrize("f, reason", [(sorts, "the inputs decide"), (leaves, "one side ends the calculation or the loop"), (gets_longer, "gets longer on one side only"), (not_followed, "cannot be followed"), (helper_not_followed, "names of with_a_file cannot be followed")], ids=lambda x: getattr(x, "__name__", ""))
def test_the_line_and_the_reason_are_named(f, reason):
    lines, first = inspect.getsourcelines(with_a_file if f is helper_not_followed else f.__wrapped__ if hasattr(f, "__wrapped__") else f)
    here = first + next(i for i, l in enumerate(lines) if "# here" in l)
    said = " ".join(steps.obstacles(f))
    print(said)
    assert reason in said and re.search(rf"test_bg_natural\.py:{here}\b", said)


# All of them

def _check(f, rows=300):
    r = compiled(f)
    x = r.draw(np.random.default_rng(3), rows)
    r.agree(x)
    return r, x


@pytest.mark.parametrize("f", EASY, ids=lambda f: f.__name__)
def test_the_copy_does_the_same_in_one_way(f):
    r, x = _check(f)
    assert not r.follower.ways()
    if f.__name__ == "swap":  # one formula, no decision
        return
    s = steps.steps_of(f)
    assert len(s.ways) == 1
    assert s.values(x)[4] == pytest.approx(np.asarray(r.results(x)), rel=1e-4, abs=1e-3)
    assert not s.torn  # no step where the student gets the same question and has to do something else


@pytest.mark.parametrize("f", WAYS, ids=lambda f: f.__name__)
def test_the_copy_does_the_same_in_several_ways(f):
    r, x = _check(f)
    try:
        s = steps.steps_of(f)
    except bg.NoSteps:
        return
    assert s.values(x)[4] == pytest.approx(np.asarray(r.results(x)), rel=1e-4, abs=1e-3)


@pytest.mark.parametrize("name", VERSIONS)
def test_all_versions_become_steps(name):
    make, small, large = VERSIONS[name]
    for size in {small, large}:
        f = make(size)
        r, x = _check(f, 100)
        s = steps.steps_of(f)
        assert len(s.ways) == 1 and not r.follower.ways()
        assert s.values(x)[4] == pytest.approx(np.asarray(r.results(x)), rel=1e-4, abs=1e-3)
    assert not steps.obstacles(make(small))


def better(new, old):
    if new < old:
        return new
    return old


@bg.rule
def shortest_with_a_helper(slow: bg.Many(bg.Real(1, 5), over=[(i, j) for i in range(6) for j in range(i + 1, 6)])):
    first = [0] + [99] * 5
    for j in range(1, 6):
        for i in range(j):
            first[j] = better(first[i] + slow[i, j] * (j - i) ** .8, first[j])
    return first[5]


@pytest.mark.parametrize("f", [shortest_with_a_helper, *(f for f in EASY if f.__name__.startswith("helper"))], ids=lambda f: f.__name__)
def test_nothing_stops_a_student_from_learning_with_helpers(f):
    """What a function is called with has a name there, and so a place. Without one the two options of better() read places that no straight-line formula tells apart"""
    _check(f, 50)
    assert not steps.obstacles(f)


def test_a_file_that_changed_after_loading_is_not_followed(tmp_path):
    """The running code counts, not what the file says now"""
    path = tmp_path / "later.py"
    text = "import behaviorgrad as bg\n\n@bg.rule\ndef bigger(x: bg.Real(-5, 5)):\n    y = 0\n    if x > 0:\n        y = x\n    return y\n"
    for now, why in (text, None), (text.replace("y = x", "y = 9"), "later.py has changed since it was loaded"):
        path.write_text(text)
        space = {"__name__": "later"}
        exec(compile(text, str(path), "exec"), space)
        path.write_text(now)
        linecache.checkcache()
        r = compiled(space["bigger"])
        assert r.follower.why == why
        assert np.asarray(r.results(np.float32([[2], [-2]]))).tolist() == [2, 0]
