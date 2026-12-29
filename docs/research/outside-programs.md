# 20 programs we didn't write

For item 7 of the [roadmap](../roadmap.md), the deciding test. **If you work on the framework, stop reading here until it is frozen for this test.**

## Before the draw

Everything in this part was committed before the 20 programs were drawn.

**Collection.** The algorithms of the [CLRS benchmark](https://github.com/google-deepmind/clrs), Python package `dm-clrs`, version 2.0.3 (Copyright DeepMind Technologies Limited, Apache License 2.0). They come from the textbook "Introduction to Algorithms" by Cormen, Leiserson, Rivest and Stein, plus a few classic ones. The collection is everything that `clrs/_src/algorithms/__init__.py` offers: 32 algorithms, of which 30 form the published benchmark CLRS-30.

**What can't take part**

1. This repository already has a `bg.rule` that calculates the same. Such a program isn't one we didn't write, and the framework was built with it. This makes the test harder, not easier: the programs left out are ones the framework is being built to learn.
2. The input can't be written as a fixed number of numbers, yes/no values or choices from a short list, as with free text.

Nothing else is a reason. We don't leave out a program because we expect it to fail.

| Left out | Rule | Because of |
|---|---|---|
| `find_maximum_subarray`, `find_maximum_subarray_kadane` | 1 | `best_stretch` in `behaviorgrad/programs/tables.py` |
| `matrix_chain_order` | 1 | `matrix_chain` in `behaviorgrad/programs/tables.py` |

Rule 2 leaves out nothing. The three algorithms on strings work on rows of letters from an alphabet of four, and that is a row of choices.

Close, but not the same, so they take part: `dag_shortest_paths` (our `shortest` has a fixed order of places and every road, this one has to find the order and roads can be missing), `lcs_length` (our `align` adds up differences between numbers), and `bubble_sort` (our `programs/sorting.py` is a game in which the student writes a sorting algorithm, not a calculation).

**Draw.** 29 are left, so no second collection is needed. [`outside_draw.py`](../../reports/behaviorgrad/outside_draw.py) sorts them by name and takes `random.Random(seed).sample(names, 20)`. The seed is the SHA-256 of the package file on PyPI, so nobody could choose it.

**How they are written**

- The algorithm stays the one of the collection: a heapsort stays a heapsort. The steps that the benchmark records for its own purposes are left out.
- Ordinary Python with lists, loops and functions. Our notation is only used for input ranges. No `bg.table`, unless there is no other way to say it.
- The inputs keep the ranges of the benchmark: numbers from 0 to 1, letters from an alphabet of four, points between -2 and 2. Our notation draws every input by itself and evenly. This changes four things:
  - Graphs: every possible road is there or not with equal odds. An undirected graph has one such value for each pair of places. The benchmark uses other odds.
  - Points: from a square, not a disc.
  - Strings: the benchmark hides the searched word in the text. Here the letters are independent, and the word may be missing.
  - Two line segments: the benchmark makes half of them cross. Here chance decides.
- Inputs that must fit together are made from independent ones inside the program, for example by sorting a row that has to be sorted.

**Sizes.** The larger size is 1.5 times the practised one, rounded up.

**Which number counts, for each of the 29.** If the original returns one number, it is that one. The others return a list or a graph, and there the number below counts. Positions start at 0.

| Program | The number that counts | Practised size | Larger |
|---|---|---|---|
| `lcs_length` | length of the longest common subsequence | 6 and 6 letters | 9 and 9 |
| `optimal_bst` | expected cost of the best search tree | 5 keys | 8 |
| `segments_intersect` | 1 if they cross, otherwise 0 (as the original) | 2 segments | none, so item 2 doesn't apply, as for the tax |
| `graham_scan`, `jarvis_march` | how many points are corners of the hull | 6 points | 9 |
| `dfs` | sum over all places: how deep the place is in its search tree | 5 places | 8 |
| `bfs` | sum over all reached places: steps from the start | 5 places | 8 |
| `topological_sort` | sum over all places: position in the order times number of the place | 5 places | 8 |
| `articulation_points` | how many places are cut points | 5 places | 8 |
| `bridges` | how many roads are bridges | 5 places | 8 |
| `strongly_connected_components` | how many components there are | 5 places | 8 |
| `mst_kruskal` | total length of all chosen roads | 5 places | 8 |
| `mst_prim` | total length of all chosen roads, from the start | 5 places | 8 |
| `bellman_ford`, `dijkstra`, `dag_shortest_paths` | sum over all reached places: distance from the start | 5 places | 8 |
| `floyd_warshall` | sum over all ordered pairs with a way between them: distance | 5 places | 8 |
| `bipartite_matching` | how many pairs are matched | 4 and 4 | 6 and 6 |
| `activity_selector` | how many activities are chosen | 8 activities | 12 |
| `task_scheduling` | total value of the chosen tasks | 8 tasks | 12 |
| `minimum`, `binary_search` | the position found (as the original) | 8 numbers | 12 |
| `quickselect` | the middle number (as the original) | 8 numbers | 12 |
| `insertion_sort`, `bubble_sort`, `heapsort`, `quicksort` | sum over the sorted row: position times number | 8 numbers | 12 |
| `naive_string_matcher`, `kmp_matcher` | position of the first match, or the length of the text if there is none (as the original) | 8 letters, word of 2 | 12, word of 3 |

**Trainings.** 10 for each program, with seeds 700 to 709.
