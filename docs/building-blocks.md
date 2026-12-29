# The building blocks

Written by `python -m behaviorgrad.blocks` from [`behaviorgrad/blocks.py`](../behaviorgrad/blocks.py). Change it there, not here.

**In a game no block needs a derivative.** The rules run exactly for every move, and the gradient of a move is a difference of win values.
Every block only has to give the same result in plain Python and compiled. That is tested for every block, every pair and 1,000 random programs.
One limit: compiled real numbers are rounded in the last bit, sometimes differently. This can decide a comparison between two real numbers that are exactly equal. Whole numbers are always exact.

**In a calculation** (`bg.rule`) every block needs the derivative below. `none` means: `bg.gradient` returns `None` for this input and names the line.

## Arithmetic

| Block | Example | Derivative | For whole numbers, flags and choices |
|---|---|---|---|
| add | `return x + y` | the usual one | the same |
| subtract | `return x - y` | the usual one | the same |
| multiply | `return x * y` | the usual one | the same |
| divide | `return x / y` | the usual one | the same |
| negative | `return -x` | the usual one | the same |
| power | `return x ** 2 + x ** 3` | the usual one | the same |
| whole division | `return x // y + x` | `a // b`: 0 | none |
| remainder | `return x % y` | `a % b`: 1 for a, -(a // b) for b | none |
| carry | `return 10 * ((a + b) // 10) + (a + b) % 10 * 3` | none | none |
| whole sum | `return a * b - a + 2 * b` | the usual one | the same |

## Curves

| Block | Example | Derivative | For whole numbers, flags and choices |
|---|---|---|---|
| root | `return bg.sqrt(x)` | the usual one | the same |
| exponential | `return bg.exp(x / 9)` | the usual one | the same |
| logarithm | `return bg.log(x)` | the usual one | the same |
| waves | `return bg.sin(x) + bg.cos(x / 2)` | the usual one | the same |
| squash | `return bg.tanh(x)` | the usual one | the same |

## Picking

| Block | Example | Derivative | For whole numbers, flags and choices |
|---|---|---|---|
| size | `return bg.abs(x)` | 1 above zero, -1 below | the same |
| smallest and largest | `return 2 * bg.min(x, y) + bg.max(x, y, 1)` | 1 for the value that is picked, 0 for the others. At a tie they share it equally | the same |
| python min and max | `return min(xs) + 3 * max(xs)` | 1 for the value that is picked, 0 for the others | none |
| sort | `a, b, c = sorted(xs)`<br>`return a + 2 * b + 3 * c` | 1 for the value that is picked, 0 for the others | none |
| pick by condition | `return bg.where(x >= y, 2 * x, y)` | that of the branch that is taken. The comparison itself adds 0 | the same |

## Questions

| Block | Example | Derivative | For whole numbers, flags and choices |
|---|---|---|---|
| if else | `if x >= y:`<br>` return 2 * x`<br>`return y - 1` | that of the branch that is taken. The comparison itself adds 0 | none |
| and or not | `if x >= 0 and not y >= 2 or x < -4:`<br>` return x`<br>`return y` | that of the branch that is taken. The comparison itself adds 0 | none |
| same answer | `if (x >= 2) == (y >= 2):`<br>` return x`<br>`return y` | that of the branch that is taken. The comparison itself adds 0 | none |
| different answer | `if (a >= 5) != (b == 3):`<br>` return 1`<br>`return 2` | that of the branch that is taken. The comparison itself adds 0 | none |
| answer as number | `return x * (x >= y) + 2 - (x == y) + int(y >= 1)` | that of the branch that is taken. The comparison itself adds 0 | none |
| flags | `if f and not g:`<br>` return x`<br>`return (f ^ g) + 2 * (f & g) + 3 * (f \| g)` | that of the branch that is taken. The comparison itself adds 0 | none |
| choice | `if how == "add":`<br>` return x + y`<br>`return x - y if how == "take" else bg.max(x, y)` | that of the branch that is taken. The comparison itself adds 0 | none |
| one of | `return 1 if a in (2, 3, 5, 7) else b` | that of the branch that is taken. The comparison itself adds 0 | none |

## Rows

| Block | Example | Derivative | For whole numbers, flags and choices |
|---|---|---|---|
| sum of a row | `return sum(xs)` | the usual one | the same |
| any and all | `return any(x >= 5 for x in xs) + 2 * all(x < 5 for x in xs)` | that of the branch that is taken. The comparison itself adds 0 | none |
| lookup | `return xs[a % 3]` | 1 for the entry that is read. The position: none | none |
| fixed table | `return (3, 1, 4, 1, 5, 9, 2, 6, 5, 3)[a]` | none | none |
| write at a position | `xs = list(xs)`<br>`xs[a % 3] = x`<br>`return xs[0] + 2 * xs[1] + 3 * xs[2]` | 1 for the value that is written, 0 for the one it replaces. The position: none | none |
| position of the smallest | `return ds.index(min(ds))` | none | none |

## Order of work

| Block | Example | Derivative | For whole numbers, flags and choices |
|---|---|---|---|
| assign and swap | `x, y = y, x`<br>`x += 1`<br>`return 2 * x - y` | passed on to where the value came from | the same |
| for loop | `total = 0`<br>`for i, y in enumerate(xs):`<br>` total = total / 2 + x * y + i`<br>`return total` | chain rule | the same |
| recursion | `def go(n): return y if n == 0 else go(n - 1) * x / 9 + 1`<br>`return go(4)` | chain rule | the same |
| while with a limit | `n = 0`<br>`while x < 9 and n < 9:`<br>` x += y`<br>` n += 1`<br>`return x` | chain rule, with the number of rounds held fixed | none |

## Only in games

| Block | Meaning |
|---|---|
| `bg.chance(p)` | True with probability p. Listing the states looks at both outcomes, a batch draws one |
| `bg.need(condition)` | the move is refused if this does not hold |
| `stages of a bg.Machine` | the state of the reward machine: a method looks at the world and names the next stage |
| `goal(s), lost(s)` | how a game without stages ends |
| `bg.opaque` | code that cannot be looked into. It gets plain numbers and runs only in plain Python |

## Not building blocks

These raise an error that names the line.

| Not possible | Write |
|---|---|
| a `while` whose end only the state decides | `while x < 9 and n < 20` |
| int(x), round(x), math.floor(x) of a real number | `x // 1`, or a comparison |
| math.sin, math.sqrt, ... | bg.sin, bg.sqrt, ... |
| a << b | `a * 2 ** 3` |
| a >> b | `a // 2 ** 3` |
| a @ b | `sum(x * y for x, y in zip(a, b))` |
| ~a | `not` for flags, or -1 - a |
