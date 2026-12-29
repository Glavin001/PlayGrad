"""Compares the 20 programs in outside.py with the original algorithms of the CLRS benchmark, on random inputs, as plain Python.

    pip install --no-deps dm-clrs==2.0.3 && pip install numpy jax chex attrs absl-py
    python reports/behaviorgrad/outside_check.py [inputs]

Never teaches, reports on or records a program: it only calls it with ordinary numbers.
"""
import importlib.util
import multiprocessing
import os
import random
import statistics
import sys
import types

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")]
from outside import PROGRAMS, pairs  # noqa: E402
from outside_draw import draw  # noqa: E402

# `import clrs` would load its neural networks and TensorFlow too. The algorithms need neither
HERE = importlib.util.find_spec("clrs").submodule_search_locations[0]
for name, path in {"clrs": HERE, "clrs._src": os.path.join(HERE, "_src"), "tensorflow": HERE}.items():
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = [path]
from clrs._src import algorithms as original  # noqa: E402


def graph(n, road, length=None):
    a = np.zeros((n, n))
    for at, (i, j) in enumerate(pairs(n)):
        a[i, j] = a[j, i] = road[at] and (1 if length is None else length[at])
    return a


def downhill(n, height, road, length=None):
    a = graph(n, road, length)
    return np.array([[a[i, j] if height[i] > height[j] else 0. for j in range(n)] for i in range(n)])


def ways(a, parent, total=0):
    """Sum over all places of the length of the way back to where the search began"""
    for i in range(len(a)):
        while parent[i] != i:
            total += a[parent[i], i]
            i = parent[i]
    return total


def in_order(following, head):
    order = [head]
    while following[order[-1]] != order[-1]:
        order.append(following[order[-1]])
    return order


def letters(row): return np.array(["ACGT".index(c) for c in row])


def matches(n, m, fits):
    a = np.zeros((n + m + 2, n + m + 2))
    a[0, 1:n + 1] = a[n + 1:n + m + 1, -1] = 1
    a[1:n + 1, n + 1:n + m + 1] = np.reshape(fits, (n, m))
    return (original.bipartite_matching(a, n, m, 0, n + m + 1)[0][1:n + 1, n + 1:n + m + 1] == 1).sum()


def all_roads(n, road, length):
    a = graph(n, road, length)
    parent = original.floyd_warshall(a)[0].astype(int)
    total = 0
    for i in range(n):
        for j in range(n):
            way = 0
            while j != i and a[parent[i, j], j]:
                way += a[parent[i, j], j]
                j = parent[i, j]
            total += way if i == j else 0
    return total


def cost(n, key, gap):
    total = sum(key) + sum(gap)
    p, q = np.array(key) / total, np.array(gap) / total
    root = original.optimal_bst(p, q)[0].astype(int)

    def deep(i, j, d):  # cost of the tree the original built, from the depth of every key and gap
        return q[i] * d if i == j else p[root[i, j]] * d + deep(i, root[i, j], d + 1) + deep(root[i, j] + 1, j, d + 1)
    return deep(0, n, 1)


def directed(n, road):
    a = np.zeros((n, n))
    a[~np.eye(n, dtype=bool)] = road
    return a


def topological(n, height, road):
    following, probes = original.topological_sort(downhill(n, height, road))
    head = int(np.argmax(probes["output"]["node"]["topo_head"]["data"]))
    return sum(i * place for i, place in enumerate(in_order(following, head)))


def tree(a, start): return sum(a[p, i] for i, p in enumerate(original.mst_prim(a, start)[0]) if p != i)


# What the original gives, turned into the number that counts
RIGHT = dict(
    activity_selector=lambda n, one_end, other_end: original.activity_selector(np.minimum(one_end, other_end), np.maximum(one_end, other_end))[0].sum(),
    bfs=lambda n, start, road: ways(graph(n, road), original.bfs(graph(n, road), start)[0]),
    binary_search=lambda n, x, numbers: original.binary_search(x, np.sort(numbers))[0],
    bipartite_matching=matches,
    dag_shortest_paths=lambda n, start, height, road, length: ways(a := downhill(n, height, road, length), original.dag_shortest_paths(a, start)[0]),
    dfs=lambda n, road: ways(a := directed(n, road), original.dfs(a)[0]),
    dijkstra=lambda n, start, road, length: ways(a := graph(n, road, length), original.dijkstra(a, start)[0]),
    floyd_warshall=all_roads,
    graham_scan=lambda n, x, y: original.graham_scan(np.array(x), np.array(y))[0].sum(),
    jarvis_march=lambda n, x, y: original.jarvis_march(np.array(x), np.array(y))[0].sum(),
    lcs_length=lambda n, m, x, y: longest(letters(x), letters(y)),
    mst_kruskal=lambda n, road, length: (original.mst_kruskal(a := graph(n, road, length))[0] * a).sum() / 2,
    mst_prim=lambda n, start, road, length: tree(graph(n, road, length), start),
    naive_string_matcher=lambda n, m, text, word: original.naive_string_matcher(letters(text), letters(word))[0],
    optimal_bst=cost,
    quickselect=lambda n, numbers: original.quickselect(np.array(numbers))[0],
    quicksort=lambda n, numbers: (original.quicksort(np.array(numbers))[0] * np.arange(n)).sum(),
    segments_intersect=lambda x, y: original.segments_intersect(np.array(x), np.array(y))[0],
    task_scheduling=lambda n, deadline, value: (original.task_scheduling(np.array(deadline), np.array(value))[0] * value).sum(),
    topological_sort=topological,
)


def longest(x, y):
    """Follows the arrows of the original from the last corner: 0 takes a letter, 1 goes up, 2 goes left"""
    arrows, i, j, taken = original.lcs_length(x, y)[0], len(x) - 1, len(y) - 1, 0
    while i >= 0 and j >= 0:
        taken += arrows[i, j] == 0
        i, j = i - (arrows[i, j] != 2), j - (arrows[i, j] != 1)
    return taken


def compare(name, size, asked):
    """One line of the table, and how many results differ"""
    f, rng = PROGRAMS[name][0](*size), random.Random(f"{name} {size}")
    results, off = [], 0
    for _ in range(asked):
        x = {k: kind.draw(rng) for k, kind in f.kinds.items()}
        results.append(f(**x))
        off += abs(results[-1] - float(RIGHT[name](*size, **x))) > 1e-9
    often = max(results.count(r) for r in set(results)) / asked
    return f"| `{name}` | {' and '.join(map(str, size)) or 'fixed'} | {off} of {asked} | {statistics.mean(results):.3f} | {statistics.pstdev(results):.3f} | {often:.0%} |", off


if __name__ == "__main__":
    asked = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    assert sorted(PROGRAMS) == sorted(RIGHT) == draw()
    jobs = [(name, size, asked) for name, (_, *sizes) in PROGRAMS.items() for size in sizes if size is not None]
    with multiprocessing.Pool() as pool:
        lines, off = zip(*pool.starmap(compare, jobs, chunksize=1))
    print("| Program | Size | Different from the original | Mean result | Standard deviation | Most common result |\n|---|---|---:|---:|---:|---:|", *lines, sep="\n")
    print("all right" if not sum(off) else f"{sum(off)} differ")
    sys.exit(bool(sum(off)))
