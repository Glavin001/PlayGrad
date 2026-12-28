"""Exhaustively compare the aggregate-only test with all small binary outcomes."""
import itertools
import unittest
from collections import defaultdict
from paired import outcomes


class PairTest(unittest.TestCase):
    def test_all_patterns(self):
        for n in range(1, 6):
            possible = defaultdict(set)
            for seq in itertools.product(range(4), repeat=n):
                both, lost, gained, neither = counts = tuple(seq.count(i) for i in range(4))
                possible[both + lost, both + gained].add(counts)
            for key, tables in possible.items():
                if len(tables) == 1:
                    self.assertIn(tuple(outcomes(n, *key).values()), tables)
                else:
                    with self.assertRaises(ValueError):
                        outcomes(n, *key)

    def test_invalid_counts(self):
        for args in [(0, 0, 0), (20, 21, 0), (20, -1, 0), (20, True, 0)]:
            with self.assertRaises(ValueError):
                outcomes(*args)


if __name__ == "__main__":
    unittest.main()
