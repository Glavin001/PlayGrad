"""Draws the 20 programs of roadmap item 7 from an outside collection. The rules: docs/research/outside-programs.md

    python reports/behaviorgrad/outside_draw.py

Needs only Python. Uses nothing of behaviorgrad.
"""
import random

# Every algorithm that clrs/_src/algorithms/__init__.py of dm-clrs 2.0.3 offers
COLLECTION = """
find_maximum_subarray find_maximum_subarray_kadane
matrix_chain_order lcs_length optimal_bst
segments_intersect graham_scan jarvis_march
dfs bfs topological_sort articulation_points bridges strongly_connected_components mst_kruskal mst_prim
bellman_ford dijkstra dag_shortest_paths floyd_warshall bipartite_matching
activity_selector task_scheduling
minimum binary_search quickselect
insertion_sort bubble_sort heapsort quicksort
naive_string_matcher kmp_matcher
""".split()

# Left out by rule 1: this repository already has a bg.rule that calculates the same
ALREADY_HERE = {
    "find_maximum_subarray": "best_stretch in behaviorgrad/programs/tables.py",
    "find_maximum_subarray_kadane": "best_stretch in behaviorgrad/programs/tables.py",
    "matrix_chain_order": "matrix_chain in behaviorgrad/programs/tables.py",
}

# Nobody chose this number: it is the SHA-256 of dm_clrs-2.0.3.tar.gz, as PyPI lists it
SEED = 0xa177affc168f42e718b17ddab6b39bb08501a7fb7df0603bdbb1cffde33f5b4e


def draw():
    return sorted(random.Random(SEED).sample(sorted(set(COLLECTION) - set(ALREADY_HERE)), 20))


if __name__ == "__main__":
    print(f"{len(COLLECTION)} in the collection, {len(COLLECTION) - len(ALREADY_HERE)} take part. Drawn:")
    print("\n".join(draw()))
