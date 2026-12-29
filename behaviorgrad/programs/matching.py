"""Two rows of numbers are matched in order, so that the differences add up to as little as possible. Every number has to be used, and one may be used several times.

The table holds the smallest total for the first i + 1 numbers of a and the first j + 1 numbers of b. `rows(8)` is the same program for longer rows.
"""
import behaviorgrad as bg


def rows(n):
    @bg.rule
    def align(a: bg.Many(bg.Real(0, 5), n), b: bg.Many(bg.Real(0, 5), n)):
        near = bg.table({(-1, -1): 0}, outside=bg.INF)
        for i in range(n):
            for j in range(n):
                near[i, j] = bg.abs(a[i] - b[j]) + bg.min(near[i - 1, j], near[i, j - 1], near[i - 1, j - 1])
        return near[n - 1, n - 1]
    return align


align = rows(5)
