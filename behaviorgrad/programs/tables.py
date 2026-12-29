"""Six ordinary programs that fill a table step by step. They were written to measure the student that works in steps, and not used while it was built.

Each comes in the size it is taught in. The function above it makes the same program for larger inputs.
"""
import behaviorgrad as bg


# The run of neighbours with the largest sum

def stretches(n):
    @bg.rule
    def best_stretch(gain: bg.Many(bg.Real(-5, 5), n)):
        here, best = bg.table(), bg.table()  # the best run that ends at i, and the best one so far
        here[0] = best[0] = gain[0]
        for i in range(1, n):
            here[i] = bg.max(here[i - 1] + gain[i], gain[i])
            best[i] = bg.max(best[i - 1], here[i])
        return best[n - 1]
    return best_stretch


best_stretch = stretches(10)


# When is everything done, if tasks wait for others?

NEEDS = {2: (0,), 3: (0, 1), 4: (2, 3), 5: (1,), 6: (3, 5), 7: (4, 5, 6)}             # task -> the tasks that have to be done first
MORE_NEEDS = {2: (0, 1), 3: (1,), 4: (2,), 5: (2, 3), 6: (0, 5), 7: (4,), 8: (3, 6, 7), 9: (5,), 10: (8, 9), 11: (7, 10)}


def plans(tasks, needs):
    @bg.rule
    def project(days: bg.Many(bg.Real(1, 9, "days"), tasks)):
        done = bg.table()
        for i in range(tasks):
            if i in needs:
                done[i] = days[i] + bg.max({j: done[j] for j in needs[i]})
            else:
                done[i] = days[i]
        return bg.max({i: done[i] for i in range(tasks)})
    return project


project = plans(8, NEEDS)


# Pick numbers with the largest sum, but never two neighbours

def picks(n):
    @bg.rule
    def no_neighbours(gain: bg.Many(bg.Real(0, 9), n)):
        best = bg.table({-2: 0, -1: 0})
        for i in range(n):
            best[i] = bg.max(best[i - 1], best[i - 2] + gain[i])
        return best[n - 1]
    return no_neighbours


no_neighbours = picks(10)


# The cheapest order to multiply matrices. Matrix i has size[i] rows and size[i + 1] columns

def chains(n):
    @bg.rule
    def matrix_chain(size: bg.Many(bg.Real(1, 5), n + 1)):
        cost = bg.table({(i, i): 0 for i in range(n)})
        for length in range(1, n):
            for i in range(n - length):
                j = i + length
                cost[i, j] = bg.min({k: cost[i, k] + cost[k + 1, j] + size[i] * size[k + 1] * size[j + 1] for k in range(i, j)})
        return cost[0, n - 1]
    return matrix_chain


matrix_chain = chains(5)


# Income tax with brackets

@bg.rule
def income_tax(income: bg.Real(0, 100, "thousand"), children: bg.Count(0, 3)):
    taxed = bg.max(income - 4 * children, 0)
    if taxed <= 12:
        return 0
    if taxed <= 40:
        return .2 * (taxed - 12)
    if taxed <= 75:
        return 5.6 + .3 * (taxed - 40)
    return 16.1 + .45 * (taxed - 75)


# What fits into a bag, with fixed weights

def bags(weights, room):
    n = len(weights)

    @bg.rule
    def knapsack(value: bg.Many(bg.Real(0, 9), n)):
        best = bg.table({(-1, r): 0 for r in range(room + 1)}, outside=-bg.INF)
        for i in range(n):
            for r in range(room + 1):
                best[i, r] = bg.max(best[i - 1, r], best[i - 1, r - weights[i]] + value[i])
        return best[n - 1, room]
    return knapsack


knapsack = bags((2, 5, 1, 4, 3), 9)
