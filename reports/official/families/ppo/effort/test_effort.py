"""Validate saved first-episode rows against their immutable actor and aggregate scores."""
from pathlib import Path
from statistics import mean, median
import unittest

from playgrad.files import read, sha

BASE = Path(__file__).parent


class Effort(unittest.TestCase):
    def test_reports(self):
        paths = sorted(BASE.glob("kinetix-*-prefix-*.json"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(run=path.stem):
                d = read(path)
                actual = Path("reports/official/results")/path.stem/"original.json"
                folder = Path("reports/modal")/path.stem
                self.assertEqual(d["run"], path.stem)
                self.assertEqual(d["original_sha256"], sha(actual))
                self.assertEqual(d["script_sha256"], sha(BASE/"score.py"))
                self.assertEqual(d["update_sha256"], sha(folder/"update.json"))
                archive = read(actual)
                self.assertEqual(d["level"], archive["level"])
                self.assertEqual(d["source"], archive["source"])
                self.assertEqual(d["evaluation_seed"], 1)
                self.assertEqual(d["attempts"], 20)
                active = d["active"]
                self.assertTrue(active and active == sorted(set(active)))
                self.assertTrue(set(active).issubset(range(6)))
                rows = {r["update"]: r for r in archive["checkpoints"]}
                first = next((u for u, r in rows.items() if r["wins"] == 20), None)
                wanted = {0, 256, max(rows)} | ({first} if first is not None else set())
                self.assertEqual(first, d["first_perfect"])
                self.assertEqual(max(rows), d["last_update"])
                self.assertEqual([p["update"] for p in d["checkpoints"]], sorted(wanted))
                for p in d["checkpoints"]:
                    u = p["update"]
                    self.assertEqual(p["sha256"], rows[u]["sha256"])
                    self.assertEqual(p["sha256"], sha(folder/f"model-{u}.msgpack"))
                    self.assertTrue(p["exact"])
                    self.assertEqual(p["delta"], dict(episode_solve_rates=0, episode_lengths=0,
                                                     episode_returns=0))
                    trials = p["trials"]
                    self.assertEqual([r["attempt"] for r in trials], list(range(20)))
                    for r in trials:
                        self.assertIn(r["outcome"], ("goal","hazard","timeout"))
                        self.assertTrue(1 <= r["steps"] <= 256)
                        if r["outcome"] == "timeout":
                            self.assertEqual(r["steps"], 256)
                        self.assertTrue(0 <= r["effort"] <= len(active)*r["steps"])
                        self.assertTrue(r["effort"] <= r["all_six_squared"] + 1e-10)
                        self.assertTrue(r["all_six_squared"] <= 6*r["steps"])
                        self.assertEqual(r["effort_per_step"], r["effort"]/r["steps"])
                    for event in ("goal","hazard","timeout"):
                        self.assertEqual(p["outcomes"][event],
                                         sum(r["outcome"] == event for r in trials))
                    self.assertEqual(p["outcomes"]["goal"], rows[u]["wins"])
                    for key, field in [("score","episode_returns"),("steps","episode_lengths")]:
                        # A double-precision audit of the emitted rows. The JAX
                        # aggregate comparison above separately requires exact equality.
                        self.assertAlmostEqual(mean(r[key] for r in trials), rows[u][field],
                                               delta=2e-5 if key == "steps" else 5e-7)
                    for subset, selected in (("all", trials), ("goals", [
                            r for r in trials if r["outcome"] == "goal"])):
                        if not selected:
                            self.assertIsNone(p[subset])
                            continue
                        self.assertEqual(len(selected), p[subset]["count"])
                        for key, stats in p[subset].items():
                            if key == "count":
                                continue
                            values = [r[key] for r in selected]
                            self.assertEqual(stats["median"], median(values))
                            self.assertAlmostEqual(stats["mean"], mean(values), places=9)

    def test_shared_initialization(self):
        for i, active in (("001", [0]), ("002", [0,1,2])):
            a, b = [read(BASE/f"kinetix-{s}-prefix-{i}.json") for s in ("jax2d","ppo")]
            self.assertEqual(a["active"], active)
            self.assertEqual(a["active"], b["active"])
            self.assertEqual(a["checkpoints"][0]["trials"], b["checkpoints"][0]["trials"])


if __name__ == "__main__":
    unittest.main()
