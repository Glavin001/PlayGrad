"""The building blocks: everything a program may be made of, and the derivative each one has in a calculation.

This is the only list. The tests take every block, every pair of blocks and random programs from it (tests/test_bg_blocks.py),
and `python -m behaviorgrad.blocks` writes docs/building-blocks.md from it.

In a game no block needs a derivative. The rules run exactly for every move, and the gradient is a difference of win values.
There a block only has to give the same result in plain Python and compiled.
"""
import inspect
from typing import NamedTuple

import behaviorgrad as bg

from .number import INSTEAD

NONE = "none"  # whole numbers, flags and choices jump over the steps of this block

real, above, digit, flag = bg.Real(-9, 9), bg.Real(1, 9), bg.Count(0, 9), bg.Flag()
row, digits, word = bg.Many(bg.Real(-9, 9), 3), bg.Many(bg.Count(0, 9), 3), bg.Choice("add", "take", "larger")


class Block(NamedTuple):
    name: str
    f: object         # a rule that uses the block
    slope: str        # its derivative in a calculation, in words
    whole: str        # the same for whole numbers, flags and choices
    group: str


BLOCKS = {}


def block(group, slope, whole="the same"):
    def keep(f):
        name = f.__name__.strip("_").replace("_", " ")
        BLOCKS[name] = Block(name, bg.rule(f), slope, whole, group)
        return f
    return keep


USUAL = "the usual one"
PICKED = "1 for the value that is picked, 0 for the others"
TAKEN = "that of the branch that is taken. The comparison itself adds 0"


# Arithmetic

@block("Arithmetic", USUAL)
def add(x: real, y: real): return x + y

@block("Arithmetic", USUAL)
def subtract(x: real, y: real): return x - y

@block("Arithmetic", USUAL)
def multiply(x: real, y: real): return x * y

@block("Arithmetic", USUAL)
def divide(x: real, y: above): return x / y

@block("Arithmetic", USUAL)
def negative(x: real): return -x

@block("Arithmetic", USUAL)
def power(x: real): return x ** 2 + x ** 3

@block("Arithmetic", "`a // b`: 0", NONE)
def whole_division(x: real, y: above): return x // y + x

@block("Arithmetic", "`a % b`: 1 for a, -(a // b) for b", NONE)
def remainder(x: real, y: above): return x % y

@block("Arithmetic", NONE, NONE)
def carry(a: digit, b: digit): return 10 * ((a + b) // 10) + (a + b) % 10 * 3

@block("Arithmetic", USUAL)
def whole_sum(a: digit, b: digit): return a * b - a + 2 * b

@block("Curves", USUAL)
def root(x: above): return bg.sqrt(x)

@block("Curves", USUAL)
def exponential(x: real): return bg.exp(x / 9)

@block("Curves", USUAL)
def logarithm(x: above): return bg.log(x)

@block("Curves", USUAL)
def waves(x: real): return bg.sin(x) + bg.cos(x / 2)

@block("Curves", USUAL)
def squash(x: real): return bg.tanh(x)


# Picking one of several

@block("Picking", "1 above zero, -1 below")
def size(x: real): return bg.abs(x)

@block("Picking", PICKED + ". At a tie they share it equally")
def smallest_and_largest(x: real, y: real): return 2 * bg.min(x, y) + bg.max(x, y, 1)

@block("Picking", PICKED, NONE)
def python_min_and_max(xs: row): return min(xs) + 3 * max(xs)

@block("Picking", PICKED, NONE)
def sort(xs: row):
    a, b, c = sorted(xs)
    return a + 2 * b + 3 * c

@block("Picking", TAKEN, NONE)
def pick_by_condition(x: real, y: real): return bg.where(x >= y, 2 * x, y)


# Questions

@block("Questions", TAKEN, NONE)
def if_else(x: real, y: real):
    if x >= y:
        return 2 * x
    return y - 1

@block("Questions", TAKEN, NONE)
def and_or_not(x: real, y: real):
    if x >= 0 and not y >= 2 or x < -4:
        return x
    return y

@block("Questions", TAKEN, NONE)
def same_answer(x: real, y: real):
    if (x >= 2) == (y >= 2):
        return x
    return y

@block("Questions", TAKEN, NONE)
def different_answer(a: digit, b: digit):
    if (a >= 5) != (b == 3):
        return 1
    return 2

@block("Questions", TAKEN, NONE)
def answer_as_number(x: real, y: real): return x * (x >= y) + 2 - (x == y) + int(y >= 1)

@block("Questions", TAKEN, NONE)
def flags(f: flag, g: flag, x: real):
    if f and not g:
        return x
    return (f ^ g) + 2 * (f & g) + 3 * (f | g)

@block("Questions", TAKEN, NONE)
def choice(how: word, x: real, y: real):
    if how == "add":
        return x + y
    return x - y if how == "take" else bg.max(x, y)

@block("Questions", TAKEN, NONE)
def one_of(a: digit, b: digit): return 1 if a in (2, 3, 5, 7) else b


# Rows

@block("Rows", USUAL)
def sum_of_a_row(xs: row): return sum(xs)

@block("Rows", TAKEN, NONE)
def any_and_all(xs: row): return any(x >= 5 for x in xs) + 2 * all(x < 5 for x in xs)

@block("Rows", "1 for the entry that is read. The position: none", NONE)
def lookup(xs: row, a: digit): return xs[a % 3]

@block("Rows", NONE, NONE)
def fixed_table(a: digit): return (3, 1, 4, 1, 5, 9, 2, 6, 5, 3)[a]

@block("Rows", "1 for the value that is written, 0 for the one it replaces. The position: none", NONE)
def write_at_a_position(xs: row, a: digit, x: real):
    xs = list(xs)
    xs[a % 3] = x
    return xs[0] + 2 * xs[1] + 3 * xs[2]

@block("Rows", NONE, NONE)
def position_of_the_smallest(ds: digits): return ds.index(min(ds))


# Order of work

@block("Order of work", "passed on to where the value came from")
def assign_and_swap(x: real, y: real):
    x, y = y, x
    x += 1
    return 2 * x - y

@block("Order of work", "chain rule")
def for_loop(x: real, xs: row):
    total = 0
    for i, y in enumerate(xs):
        total = total / 2 + x * y + i
    return total

@block("Order of work", "chain rule")
def recursion(x: real, y: real):
    def go(n): return y if n == 0 else go(n - 1) * x / 9 + 1
    return go(4)

@block("Order of work", "chain rule, with the number of rounds held fixed", NONE)
def while_with_a_limit(x: real, y: above):
    n = 0
    while x < 9 and n < 9:
        x += y
        n += 1
    return x


GAMES = {  # these only exist in games. tests/test_bg_blocks.py runs all of them in one game
    "bg.chance(p)": "True with probability p. Listing the states looks at both outcomes, a batch draws one",
    "bg.need(condition)": "the move is refused if this does not hold",
    "stages of a bg.Machine": "the state of the reward machine: a method looks at the world and names the next stage",
    "goal(s), lost(s)": "how a game without stages ends",
    "bg.opaque": "code that cannot be looked into. It gets plain numbers and runs only in plain Python",
}

NOT = {
    "a `while` whose end only the state decides": "`while x < 9 and n < 20`",
    "int(x), round(x), math.floor(x) of a real number": "`x // 1`, or a comparison",
    "math.sin, math.sqrt, ...": "bg.sin, bg.sqrt, ...",
} | {f"a {sign} b" if name != "invert" else "~a": instead if "`" in instead else f"`{instead}`" for name, (sign, instead) in INSTEAD.items()}


def page():
    """docs/building-blocks.md"""
    text = ["# The building blocks", "",
            "Written by `python -m behaviorgrad.blocks` from [`behaviorgrad/blocks.py`](../behaviorgrad/blocks.py). Change it there, not here.", "",
            "**In a game no block needs a derivative.** The rules run exactly for every move, and the gradient of a move is a difference of win values.",
            "Every block only has to give the same result in plain Python and compiled. That is tested for every block, every pair and 1,000 random programs.",
            "One limit: compiled real numbers are rounded in the last bit, sometimes differently. This can decide a comparison between two real numbers that are exactly equal. Whole numbers are always exact.", "",
            "**In a calculation** (`bg.rule`) every block needs the derivative below. `none` means: `bg.gradient` returns `None` for this input and names the line."]
    for group in dict.fromkeys(b.group for b in BLOCKS.values()):
        text += ["", f"## {group}", "", "| Block | Example | Derivative | For whole numbers, flags and choices |", "|---|---|---|---|"]
        for b in BLOCKS.values():
            if b.group == group:
                _, head, *body = inspect.getsource(b.f).rstrip().split("\n")
                lines = inspect.cleandoc("\n" + "\n".join(body)).split("\n") if body else [head.split("): ", 1)[1]]
                code = "<br>".join("`" + line.replace("|", "\\|").replace("    ", "\u2003") + "`" for line in lines)
                text.append(f"| {b.name} | {code} | {b.slope} | {b.whole} |")
    text += ["", "## Only in games", "", "| Block | Meaning |", "|---|---|"] + [f"| `{k}` | {v} |" for k, v in GAMES.items()]
    text += ["", "## Not building blocks", "", "These raise an error that names the line.", "", "| Not possible | Write |", "|---|---|"] + [f"| {k} | {v} |" for k, v in NOT.items()]
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    from pathlib import Path
    (Path(__file__).parent.parent / "docs" / "building-blocks.md").write_text(page())
