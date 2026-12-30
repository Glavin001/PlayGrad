"""Seven calculations, written 14 times in ordinary Python, the way different authors would. Nobody has to know bg.table for them.

They are the test of the first two items of docs/roadmap.md: a student has to learn every one of them equally well, and also be right on larger inputs.
Every function makes its program for n numbers (or n places). VERSIONS has the size it is taught in and the larger one.
"""
import functools

import behaviorgrad as bg


# Stock: every day some of it comes in or goes out. How much has to be there at the start, so that it never runs out?

def stock_if(n):
    @bg.rule
    def stock(change: bg.Many(bg.Count(-5, 5), n)):
        level = low = 0
        for c in change:
            level += c
            if level < low:
                low = level
        return -low
    return stock


def stock_min(n):
    @bg.rule
    def stock(change: bg.Many(bg.Count(-5, 5), n)):
        level = low = 0
        for c in change:
            level += c
            low = min(low, level)
        return -low
    return stock


def stock_list(n):
    @bg.rule
    def stock(change: bg.Many(bg.Count(-5, 5), n)):
        level = [0]
        for c in change:
            level.append(level[-1] + c)
        return -min(level)
    return stock


def stock_backwards(n):
    @bg.rule
    def stock(change: bg.Many(bg.Count(-5, 5), n)):
        need = 0
        for c in reversed(change):
            need = max(0, need - c)
        return need
    return stock


# Best stretch: the run of neighbours with the largest sum

def stretch_max(n):
    @bg.rule
    def stretch(gain: bg.Many(bg.Real(-5, 5), n)):
        here = best = gain[0]
        for x in gain[1:]:
            here = max(here + x, x)
            best = max(best, here)
        return best
    return stretch


def stretch_if(n):
    @bg.rule
    def stretch(gain: bg.Many(bg.Real(-5, 5), n)):
        here, best = 0, -99
        for x in gain:
            here += x
            if here > best:
                best = here
            if here < 0:
                here = 0
        return best
    return stretch


# No neighbours: pick numbers with the largest sum, but never two neighbours

def neighbours_names(n):
    @bg.rule
    def neighbours(gain: bg.Many(bg.Real(0, 9), n)):
        take = skip = 0
        for x in gain:
            take, skip = skip + x, max(take, skip)
        return max(take, skip)
    return neighbours


def neighbours_list(n):
    @bg.rule
    def neighbours(gain: bg.Many(bg.Real(0, 9), n)):
        best = [0, 0]
        for x in gain:
            best.append(max(best[-1], best[-2] + x))
        return best[-1]
    return neighbours


# Shortest way: from the first place to the last one. The road from i to j is (j - i) ** .8 km long

def _roads(n): return [(i, j) for i in range(n) for j in range(i + 1, n)]


def shortest_min(n):
    @bg.rule
    def shortest(slow: bg.Many(bg.Real(1, 5, "min per km"), over=_roads(n))):
        first = [0]
        for j in range(1, n):
            first.append(min(first[i] + slow[i, j] * (j - i) ** .8 for i in range(j)))
        return first[n - 1]
    return shortest


def shortest_if(n):
    @bg.rule
    def shortest(slow: bg.Many(bg.Real(1, 5, "min per km"), over=_roads(n))):
        first = [0] + [99] * (n - 1)
        for j in range(1, n):
            for i in range(j):
                way = first[i] + slow[i, j] * (j - i) ** .8
                if way < first[j]:
                    first[j] = way
        return first[n - 1]
    return shortest


def shortest_function(n):
    @bg.rule
    def shortest(slow: bg.Many(bg.Real(1, 5, "min per km"), over=_roads(n))):
        @functools.cache
        def first(j):
            return min(first(i) + slow[i, j] * (j - i) ** .8 for i in range(j)) if j else 0
        return first(n - 1)
    return shortest


# Income tax with four brackets

def tax(_):
    @bg.rule
    def tax(income: bg.Real(0, 100, "thousand"), children: bg.Count(0, 3)):
        left = max(income - 4 * children, 0)
        tax = 0
        for start, rate in (75, .45), (40, .3), (12, .2):
            if left > start:
                tax += (left - start) * rate
                left = start
        return tax
    return tax


# Matching: every number of one row gets a partner in the other one, in the same order. The smallest sum of distances

def matching(n):
    @bg.rule
    def matching(a: bg.Many(bg.Real(0, 5), n), b: bg.Many(bg.Real(0, 5), n)):
        row = [0] + [99] * n
        for x in a:
            new = [99]
            for j, y in enumerate(b):
                new.append(abs(x - y) + min(row[j], row[j + 1], new[j]))
            row = new
        return row[-1]
    return matching


# Matrices: the cheapest order to multiply n of them

def matrices(n):
    @bg.rule
    def matrices(size: bg.Many(bg.Real(1, 5), n + 1)):
        cost = {(i, i): 0 for i in range(n)}
        for length in range(1, n):
            for i in range(n - length):
                j = i + length
                best = 9999
                for k in range(i, j):
                    c = cost[i, k] + cost[k + 1, j] + size[i] * size[k + 1] * size[j + 1]
                    if c < best:
                        best = c
                cost[i, j] = best
        return cost[0, n - 1]
    return matrices


# Addition as in school, the last digit comes first. The digits are written on the way, and what is carried in the end is the result

def addition(n):
    @bg.rule
    def add(a: bg.Many(bg.Count(0, 9), n), b: bg.Many(bg.Count(0, 9), n)):
        carry, digits = 0, []
        for x, y in zip(a, b):
            total = x + y + carry
            digits.append(total % 10)
            carry = total // 10
        return carry
    return add


VERSIONS = {  # name: (program, size it is taught in, larger size)
    "stock, if": (stock_if, 6, 9), "stock, min": (stock_min, 6, 9), "stock, list": (stock_list, 6, 9), "stock, backwards": (stock_backwards, 6, 9),
    "stretch, max": (stretch_max, 8, 12), "stretch, if": (stretch_if, 8, 12), "neighbours, two names": (neighbours_names, 8, 12), "neighbours, list": (neighbours_list, 8, 12),
    "shortest, min": (shortest_min, 6, 9), "shortest, if": (shortest_if, 6, 9), "shortest, function": (shortest_function, 6, 9),
    "tax": (tax, None, None), "matching": (matching, 4, 6), "matrices": (matrices, 4, 6)}
