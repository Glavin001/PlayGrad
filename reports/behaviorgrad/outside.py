"""The 20 programs of roadmap item 7. If you work on the framework, don't read them until it is frozen for this test.

They are rewritten from the CLRS benchmark, package dm-clrs 2.0.3, https://github.com/google-deepmind/clrs
Copyright DeepMind Technologies Limited, Apache License 2.0. Changed: written in plain Python, without the recording of
steps for the benchmark, and each returns a single number.

How they were picked, what the number means and what was left out: docs/research/outside-programs.md
Compared with the originals by outside_check.py. Not one of them has been taught, reported on or recorded with the framework.

Each function takes a size and returns the program. PROGRAMS at the end has the sizes.
"""
import math

import behaviorgrad as bg

SEEDS = range(700, 710)
Share = bg.Real(0, 1)
Letter = bg.Choice("A", "C", "G", "T")


def pairs(n):
    """Every two places once"""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


# Rows of numbers

def binary_search(n):
    @bg.rule
    def binary_search(x: Share, numbers: bg.Many(Share, n)):
        row = sorted(numbers)
        low, high = 0, n - 1
        while low < high:
            mid = (low + high) // 2
            if x <= row[mid]:
                high = mid
            else:
                low = mid + 1
        return high
    return binary_search


def partition(row, first, last):
    """Puts the last number where it belongs: smaller ones before it, larger ones after it. Returns its position"""
    pivot = row[last]
    i = first
    for j in range(first, last):
        if row[j] <= pivot:
            row[i], row[j] = row[j], row[i]
            i += 1
    row[i], row[last] = row[last], row[i]
    return i


def quickselect(n):
    @bg.rule
    def quickselect(numbers: bg.Many(Share, n)):
        row = list(numbers)
        first, last = 0, n - 1
        while True:
            at = partition(row, first, last)
            if at == n // 2:
                return row[at]
            if at > n // 2:
                last = at - 1
            else:
                first = at + 1
    return quickselect


def quicksort(n):
    def sort(row, first, last):
        if first < last:
            at = partition(row, first, last)
            sort(row, first, at - 1)
            sort(row, at + 1, last)

    @bg.rule
    def quicksort(numbers: bg.Many(Share, n)):
        row = list(numbers)
        sort(row, 0, n - 1)
        return sum(i * x for i, x in enumerate(row))
    return quicksort


# Choosing the best next one

def activity_selector(n):
    @bg.rule
    def activity_selector(one_end: bg.Many(Share, n), other_end: bg.Many(Share, n)):
        start = [min(a, b) for a, b in zip(one_end, other_end)]
        finish = [max(a, b) for a, b in zip(one_end, other_end)]
        chosen, free = 0, 0
        for i in sorted(range(n), key=lambda i: finish[i]):
            if start[i] >= free:
                chosen += 1
                free = finish[i]
        return chosen
    return activity_selector


def task_scheduling(n):
    @bg.rule
    def task_scheduling(deadline: bg.Many(bg.Count(1, n), n), value: bg.Many(Share, n)):
        total = time = 0
        for i in sorted(range(n), key=lambda i: value[i], reverse=True):
            if time < deadline[i]:
                total += value[i]
                time += 1
        return total
    return task_scheduling


# Tables

def lcs_length(n, m):
    @bg.rule
    def lcs_length(x: bg.Many(Letter, n), y: bg.Many(Letter, m)):
        longest = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n):
            for j in range(m):
                if x[i] == y[j]:
                    longest[i + 1][j + 1] = longest[i][j] + 1
                else:
                    longest[i + 1][j + 1] = max(longest[i][j + 1], longest[i + 1][j])
        return longest[n][m]
    return lcs_length


def optimal_bst(n):
    @bg.rule
    def optimal_bst(key: bg.Many(Share, n), gap: bg.Many(Share, n + 1)):
        """How often each key is searched, and each gap between the keys"""
        total = sum(key) + sum(gap)
        p = [x / total for x in key]
        q = [x / total for x in gap]
        cost = [[0] * (n + 1) for _ in range(n + 1)]
        weight = [[0] * (n + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            cost[i][i] = weight[i][i] = q[i]
        for size in range(1, n + 1):
            for i in range(n + 1 - size):
                j = i + size
                weight[i][j] = weight[i][j - 1] + p[j - 1] + q[j]
                cost[i][j] = weight[i][j] + min(cost[i][root] + cost[root + 1][j] for root in range(i, j))
        return cost[0][n]
    return optimal_bst


# Text

def naive_string_matcher(n, m):
    @bg.rule
    def naive_string_matcher(text: bg.Many(Letter, n), word: bg.Many(Letter, m)):
        for s in range(n - m + 1):
            if all(text[s + j] == word[j] for j in range(m)):
                return s
        return n
    return naive_string_matcher


# Points in the plane

def turn(a, b, c):
    """Above 0 if the way from a over b to c turns left, below 0 if it turns right"""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect():
    def within(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    @bg.rule
    def segments_intersect(x: bg.Many(Share, 4), y: bg.Many(Share, 4)):
        a, b, c, d = zip(x, y)
        side_a, side_b = turn(c, d, a), turn(c, d, b)
        side_c, side_d = turn(a, b, c), turn(a, b, d)
        if (side_a > 0 > side_b or side_a < 0 < side_b) and (side_c > 0 > side_d or side_c < 0 < side_d):
            return 1
        if side_a == 0 and within(c, d, a) or side_b == 0 and within(c, d, b):
            return 1
        if side_c == 0 and within(a, b, c) or side_d == 0 and within(a, b, d):
            return 1
        return 0
    return segments_intersect


def graham_scan(n):
    @bg.rule
    def graham_scan(x: bg.Many(bg.Real(-2, 2), n), y: bg.Many(bg.Real(-2, 2), n)):
        points = list(zip(x, y))
        lowest = min(points, key=lambda p: (p[1], p[0]))
        points.remove(lowest)
        points.sort(key=lambda p: math.atan2(p[1] - lowest[1], p[0] - lowest[0]))
        hull = [lowest]
        for p in points:
            while len(hull) >= 2 and turn(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        return len(hull)
    return graham_scan


def jarvis_march(n):
    @bg.rule
    def jarvis_march(x: bg.Many(bg.Real(-2, 2), n), y: bg.Many(bg.Real(-2, 2), n)):
        points = list(zip(x, y))
        first = min(range(n), key=lambda i: (y[i], x[i]))
        corners, here = 0, first
        while True:
            corners += 1
            end = None
            for i in range(n):
                if i != here and (end is None or turn(points[here], points[end], points[i]) < 0):
                    end = i
            here = end
            if here == first:
                return corners
    return jarvis_march


# Places and roads. Everything is there or not with equal odds

def dfs(n):
    @bg.rule
    def dfs(road: bg.Many(bg.Flag(), over=[(i, j) for i in range(n) for j in range(n) if i != j])):
        depth = {}

        def visit(i, d):
            depth[i] = d
            for j in range(n):
                if j != i and road[i, j] and j not in depth:
                    visit(j, d + 1)

        for i in range(n):
            if i not in depth:
                visit(i, 0)
        return sum(depth.values())
    return dfs


def bfs(n):
    @bg.rule
    def bfs(start: bg.Count(0, n - 1), road: bg.Many(bg.Flag(), over=pairs(n))):
        near = [[] for _ in range(n)]
        for i, j in pairs(n):
            if road[i, j]:
                near[i].append(j)
                near[j].append(i)
        steps = {start: 0}
        layer = [start]
        while layer:
            following = []
            for i in layer:
                for j in near[i]:
                    if j not in steps:
                        steps[j] = steps[i] + 1
                        following.append(j)
            layer = following
        return sum(steps.values())
    return bfs


def topological_sort(n):
    @bg.rule
    def topological_sort(height: bg.Many(Share, n), road: bg.Many(bg.Flag(), over=pairs(n))):
        """Roads only lead downhill, so they never lead back"""
        down = [[] for _ in range(n)]
        for i, j in pairs(n):
            if road[i, j]:
                if height[i] > height[j]:
                    down[i].append(j)
                else:
                    down[j].append(i)
        seen, finished = set(), []

        def visit(i):
            seen.add(i)
            for j in down[i]:
                if j not in seen:
                    visit(j)
            finished.append(i)

        for i in range(n):
            if i not in seen:
                visit(i)
        return sum(position * place for position, place in enumerate(reversed(finished)))
    return topological_sort


def dag_shortest_paths(n):
    @bg.rule
    def dag_shortest_paths(start: bg.Count(0, n - 1), height: bg.Many(Share, n), road: bg.Many(bg.Flag(), over=pairs(n)),
                           length: bg.Many(Share, over=pairs(n))):
        """Roads only lead downhill, so they never lead back"""
        down = [[] for _ in range(n)]
        for i, j in pairs(n):
            if road[i, j]:
                if height[i] > height[j]:
                    down[i].append((j, length[i, j]))
                else:
                    down[j].append((i, length[i, j]))
        seen, finished = set(), []

        def visit(i):
            seen.add(i)
            for j, _ in down[i]:
                if j not in seen:
                    visit(j)
            finished.append(i)

        visit(start)
        distance = {start: 0}
        for i in reversed(finished):
            for j, far in down[i]:
                if j not in distance or distance[i] + far < distance[j]:
                    distance[j] = distance[i] + far
        return sum(distance.values())
    return dag_shortest_paths


def network(n, road, length):
    """near[i][j]: how long the road from i to j is, for the roads that are there"""
    near = [{} for _ in range(n)]
    for i, j in pairs(n):
        if road[i, j]:
            near[i][j] = near[j][i] = length[i, j]
    return near


def dijkstra(n):
    @bg.rule
    def dijkstra(start: bg.Count(0, n - 1), road: bg.Many(bg.Flag(), over=pairs(n)), length: bg.Many(Share, over=pairs(n))):
        near = network(n, road, length)
        distance = {start: 0}
        waiting, done = {start}, set()
        while waiting:
            i = min(waiting, key=lambda i: distance[i])
            waiting.remove(i)
            done.add(i)
            for j, far in near[i].items():
                if j not in done and (j not in distance or distance[i] + far < distance[j]):
                    distance[j] = distance[i] + far
                    waiting.add(j)
        return sum(distance.values())
    return dijkstra


def floyd_warshall(n):
    @bg.rule
    def floyd_warshall(road: bg.Many(bg.Flag(), over=pairs(n)), length: bg.Many(Share, over=pairs(n))):
        distance = [[0 if i == j else math.inf for j in range(n)] for i in range(n)]
        for i, j in pairs(n):
            if road[i, j]:
                distance[i][j] = distance[j][i] = length[i, j]
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    distance[i][j] = min(distance[i][j], distance[i][k] + distance[k][j])
        return sum(d for row in distance for d in row if d < math.inf)
    return floyd_warshall


def mst_prim(n):
    @bg.rule
    def mst_prim(start: bg.Count(0, n - 1), road: bg.Many(bg.Flag(), over=pairs(n)), length: bg.Many(Share, over=pairs(n))):
        near = network(n, road, length)
        joined, total = set(), 0
        waiting = {start: 0}                    # the shortest road that connects each place next to the tree
        while waiting:
            i = min(waiting, key=lambda i: waiting[i])
            total += waiting.pop(i)
            joined.add(i)
            for j, far in near[i].items():
                if j not in joined and (j not in waiting or far < waiting[j]):
                    waiting[j] = far
        return total
    return mst_prim


def mst_kruskal(n):
    @bg.rule
    def mst_kruskal(road: bg.Many(bg.Flag(), over=pairs(n)), length: bg.Many(Share, over=pairs(n))):
        leader = list(range(n))

        def find(i):
            while leader[i] != i:
                i = leader[i]
            return i

        total = 0
        for i, j in sorted((pair for pair in pairs(n) if road[pair]), key=lambda pair: length[pair]):
            a, b = find(i), find(j)
            if a != b:
                leader[min(a, b)] = max(a, b)
                total += length[i, j]
        return total
    return mst_kruskal


def bipartite_matching(n, m):
    @bg.rule
    def bipartite_matching(fits: bg.Many(bg.Flag(), over=[(i, j) for i in range(n) for j in range(m)])):
        """A flow from a source over the left side and the right side to a sink. Every connection carries at most 1"""
        source, sink = 0, n + m + 1
        room = [[0] * (n + m + 2) for _ in range(n + m + 2)]
        for i in range(n):
            room[source][1 + i] = 1
            for j in range(m):
                room[1 + i][1 + n + j] = fits[i, j]
        for j in range(m):
            room[1 + n + j][sink] = 1
        matched = 0
        while True:
            came_from = {source: None}
            layer = [source]
            while layer and sink not in came_from:
                following = []
                for u in layer:
                    for v in range(n + m + 2):
                        if room[u][v] and v not in came_from:
                            came_from[v] = u
                            following.append(v)
                layer = following
            if sink not in came_from:
                return matched
            v = sink
            while v != source:
                u = came_from[v]
                room[u][v] -= 1
                room[v][u] += 1
                v = u
            matched += 1
    return bipartite_matching


# name: the function above, the practised size, the larger size. Two line segments have no size
PROGRAMS = {f.__name__: (f, practised, larger) for f, practised, larger in [
    (activity_selector, (8,), (12,)),
    (bfs, (5,), (8,)),
    (binary_search, (8,), (12,)),
    (bipartite_matching, (4, 4), (6, 6)),
    (dag_shortest_paths, (5,), (8,)),
    (dfs, (5,), (8,)),
    (dijkstra, (5,), (8,)),
    (floyd_warshall, (5,), (8,)),
    (graham_scan, (6,), (9,)),
    (jarvis_march, (6,), (9,)),
    (lcs_length, (6, 6), (9, 9)),
    (mst_kruskal, (5,), (8,)),
    (mst_prim, (5,), (8,)),
    (naive_string_matcher, (8, 2), (12, 3)),
    (optimal_bst, (5,), (8,)),
    (quickselect, (8,), (12,)),
    (quicksort, (8,), (12,)),
    (segments_intersect, (), None),
    (task_scheduling, (8,), (12,)),
    (topological_sort, (5,), (8,)),
]}
