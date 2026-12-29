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

## The 20 drawn

The part above was committed and pushed as `b567b78`, before the draw. This is what `python reports/behaviorgrad/outside_draw.py` gives. The programs are in [`reports/behaviorgrad/outside.py`](../../reports/behaviorgrad/outside.py), and which number counts is in the table above.

| | Program | Original in `clrs/_src/algorithms/` | Inputs | Practised size | Larger |
|---:|---|---|---|---:|---:|
| 1 | `activity_selector` | `greedy.py` | two ends for each activity, 0 to 1. The smaller one is the start | 8 | 12 |
| 2 | `bfs` | `graphs.py` | a start, a yes/no for each pair of places | 5 | 8 |
| 3 | `binary_search` | `searching.py` | the number to find, and the row, 0 to 1. The program sorts the row first | 8 | 12 |
| 4 | `bipartite_matching` | `graphs.py` | a yes/no for each left and right pair | 4 and 4 | 6 and 6 |
| 5 | `dag_shortest_paths` | `graphs.py` | a start, a height for each place (0 to 1), a yes/no and a length (0 to 1) for each pair. Roads lead downhill | 5 | 8 |
| 6 | `dfs` | `graphs.py` | a yes/no for each ordered pair of places | 5 | 8 |
| 7 | `dijkstra` | `graphs.py` | a start, a yes/no and a length (0 to 1) for each pair | 5 | 8 |
| 8 | `floyd_warshall` | `graphs.py` | a yes/no and a length (0 to 1) for each pair | 5 | 8 |
| 9 | `graham_scan` | `geometry.py` | x and y of each point, -2 to 2 | 6 | 9 |
| 10 | `jarvis_march` | `geometry.py` | x and y of each point, -2 to 2 | 6 | 9 |
| 11 | `lcs_length` | `dynamic_programming.py` | two rows of letters A, C, G, T | 6 and 6 | 9 and 9 |
| 12 | `mst_kruskal` | `graphs.py` | a yes/no and a length (0 to 1) for each pair | 5 | 8 |
| 13 | `mst_prim` | `graphs.py` | a start, a yes/no and a length (0 to 1) for each pair | 5 | 8 |
| 14 | `naive_string_matcher` | `strings.py` | text and word, letters A, C, G, T | 8 and 2 | 12 and 3 |
| 15 | `optimal_bst` | `dynamic_programming.py` | how often each key and each gap is searched, 0 to 1. The program divides by the total | 5 | 8 |
| 16 | `quickselect` | `searching.py` | a row, 0 to 1 | 8 | 12 |
| 17 | `quicksort` | `sorting.py` | a row, 0 to 1 | 8 | 12 |
| 18 | `segments_intersect` | `geometry.py` | x and y of four ends, 0 to 1 | fixed | none |
| 19 | `task_scheduling` | `greedy.py` | a deadline from 1 to the number of tasks, and a value from 0 to 1, for each task | 8 | 12 |
| 20 | `topological_sort` | `graphs.py` | a height for each place (0 to 1), a yes/no for each pair. Roads lead downhill | 5 | 8 |

Nine of the 29 weren't drawn: `articulation_points`, `bellman_ford`, `bridges`, `bubble_sort`, `heapsort`, `insertion_sort`, `kmp_matcher`, `minimum` and `strongly_connected_components`.

**No program has been run through the framework**, not even to see whether it works: no training, no report, no gradient, no recording. Which ones it can learn is unknown.

**From here on no program is exchanged or changed.** If one has a mistake, it is corrected and listed under "Corrections".

**Where the text of a program differs from the original.** The method is the same, and so are the results. Depth-first searches call themselves instead of keeping a list by hand, `graham_scan` and `naive_string_matcher` use Python's lists and `all`, and `quickselect` loops instead of calling itself. `math.atan2` stays in `graham_scan`, as in the original, although our language has no counterpart to it.

**`task_scheduling` isn't the method of the textbook.** The benchmark only compares a task's deadline with the number of tasks chosen so far. So its total isn't always the best possible one. We follow the benchmark.

## Are the programs right?

[`outside_check.py`](../../reports/behaviorgrad/outside_check.py) runs each program as plain Python and compares it with the original algorithm from the package, on 2,000 random inputs per size. Where the original returns a list or a graph, the script calculates the number that counts from it. **No result differs** by more than 0.000000001.

The last three columns describe the correct results. They matter for reading the test later: in some programs the same result comes up often.

| Program | Size | Different from the original | Mean result | Standard deviation | Most common result |
|---|---|---:|---:|---:|---:|
| `activity_selector` | 8 | 0 of 2000 | 2.886 | 0.827 | 46% |
| `activity_selector` | 12 | 0 of 2000 | 3.592 | 0.931 | 37% |
| `bfs` | 5 | 0 of 2000 | 5.154 | 2.229 | 24% |
| `bfs` | 8 | 0 of 2000 | 10.763 | 2.394 | 23% |
| `binary_search` | 8 | 0 of 2000 | 3.814 | 2.383 | 21% |
| `binary_search` | 12 | 0 of 2000 | 5.891 | 3.639 | 15% |
| `bipartite_matching` | 4 and 4 | 0 of 2000 | 3.534 | 0.590 | 58% |
| `bipartite_matching` | 6 and 6 | 0 of 2000 | 5.782 | 0.442 | 79% |
| `dag_shortest_paths` | 5 | 0 of 2000 | 0.755 | 0.948 | 38% |
| `dag_shortest_paths` | 8 | 0 of 2000 | 1.533 | 1.611 | 25% |
| `dfs` | 5 | 0 of 2000 | 7.399 | 2.439 | 30% |
| `dfs` | 8 | 0 of 2000 | 24.768 | 3.328 | 29% |
| `dijkstra` | 5 | 0 of 2000 | 2.374 | 1.392 | 6% |
| `dijkstra` | 8 | 0 of 2000 | 4.296 | 1.886 | 1% |
| `floyd_warshall` | 5 | 0 of 2000 | 12.003 | 6.037 | 0% |
| `floyd_warshall` | 8 | 0 of 2000 | 34.393 | 11.507 | 0% |
| `graham_scan` | 6 | 0 of 2000 | 4.666 | 0.726 | 48% |
| `graham_scan` | 9 | 0 of 2000 | 5.709 | 0.956 | 39% |
| `jarvis_march` | 6 | 0 of 2000 | 4.689 | 0.719 | 49% |
| `jarvis_march` | 9 | 0 of 2000 | 5.673 | 0.936 | 38% |
| `lcs_length` | 6 and 6 | 0 of 2000 | 2.914 | 0.821 | 48% |
| `lcs_length` | 9 and 9 | 0 of 2000 | 4.659 | 0.928 | 41% |
| `mst_kruskal` | 5 | 0 of 2000 | 1.470 | 0.584 | 0% |
| `mst_kruskal` | 8 | 0 of 2000 | 2.066 | 0.700 | 0% |
| `mst_prim` | 5 | 0 of 2000 | 1.387 | 0.699 | 6% |
| `mst_prim` | 8 | 0 of 2000 | 2.085 | 0.731 | 1% |
| `naive_string_matcher` | 8 and 2 | 0 of 2000 | 6.003 | 2.816 | 62% |
| `naive_string_matcher` | 12 and 3 | 0 of 2000 | 10.848 | 2.945 | 85% |
| `optimal_bst` | 5 | 0 of 2000 | 2.849 | 0.154 | 0% |
| `optimal_bst` | 8 | 0 of 2000 | 3.326 | 0.136 | 0% |
| `quickselect` | 8 | 0 of 2000 | 0.552 | 0.158 | 0% |
| `quickselect` | 12 | 0 of 2000 | 0.538 | 0.135 | 0% |
| `quicksort` | 8 | 0 of 2000 | 18.660 | 3.007 | 0% |
| `quicksort` | 12 | 0 of 2000 | 43.871 | 5.734 | 0% |
| `segments_intersect` | fixed | 0 of 2000 | 0.230 | 0.421 | 77% |
| `task_scheduling` | 8 | 0 of 2000 | 3.019 | 0.713 | 0% |
| `task_scheduling` | 12 | 0 of 2000 | 4.476 | 0.847 | 0% |
| `topological_sort` | 5 | 0 of 2000 | 16.982 | 4.985 | 12% |
| `topological_sort` | 8 | 0 of 2000 | 88.510 | 16.043 | 4% |

## Corrections

None so far.
