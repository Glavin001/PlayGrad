"""Run directly with the original offline Kinetix venv, from repository root."""
import itertools
import unittest

import numpy as np
from branch import intervene
from playgrad.files import read, sha
from replay import GAMES, HERE, crossing, pairs, rows


class Retention(unittest.TestCase):
    def test_parameters(self):
        names = ["actor/['net'][0][0]", "actor/['obs_norm'][0]", "actor/['obs_norm'][1]"]
        x = {k:np.zeros(2) for k in names}
        y = {k:np.ones(2) for k in names}
        mixed = crossing(x,y)
        self.assertIs(mixed[names[0]], x[names[0]])
        for k in names[1:]:
            self.assertIs(mixed[k], y[k])
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            crossing(x,{**y,names[1]:np.zeros(3)})

    def test_intervention(self):
        policy = intervene(lambda obs: obs, lambda obs:-obs, 2)
        self.assertEqual([policy(i) for i in range(5)], [0,1,-2,3,4])

        transition = intervene(lambda obs: obs, lambda obs:-obs, 2, handoff=True)
        self.assertEqual([transition(i) for i in range(5)], [0,1,-2,-3,-4])

    def test_archived(self):
        for game in GAMES:
            with self.subTest(game=game):
                d = read(HERE/f"{game}.json")
                task, run, folder, expected = rows(d["run"])
                self.assertEqual(d["source"], sha(HERE/"replay.py"))
                self.assertEqual(d["manifest"], sha(folder/"native-curve.json"))
                self.assertEqual(d["task"],task)
                self.assertEqual(d["run"], f"transfer-{game}-001")
                self.assertEqual(d["actors"], {str(r["update"]):r["actor_sha256"] for r in expected})
                focus = read(run.parent/"feedback/selection.json")["peak"] if game=="cartpole" else None
                self.assertEqual(d["anchor"],focus)
                keys = [(e["network"],e["normalization"]) for e in d["episodes"]]
                self.assertEqual(keys,pairs([r["update"] for r in expected],focus))
                for e in d["episodes"]:
                    if e["network"] == e["normalization"]:
                        control = read(folder/f"{e['network']:06d}/native.json")
                        for k in ("steps","event","trajectory","score"):
                            self.assertEqual(e[k],control[k])
                    self.assertTrue(np.isfinite(e["score"]))
                    self.assertIn(e["event"], ("goal","hazard","timeout"))

    def test_branch(self):
        data = read(HERE/"branch.json")
        self.assertEqual(data["source"],sha(HERE/"branch.py"))
        self.assertEqual(data["evidence"],sha(HERE/"cartpole.json"))
        d = read(HERE/"cartpole.json")
        anchor = d["anchor"]
        updates = (anchor, min(int(k) for k in d["actors"] if int(k)>anchor))
        index = {(e["network"],e["normalization"]):e for e in d["episodes"]}
        self.assertEqual([(r["network"],r["mean"],r["variance"]) for r in data["factorial"]],
                         list(itertools.product(updates,repeat=3)))
        for r in data["factorial"]:
            if r["mean"] == r["variance"]:
                self.assertEqual(r["trajectory"],index[r["network"],r["mean"]]["trajectory"])
        self.assertEqual([(r["base"],r["other"],r["decision"]) for r in data["switches"]],
                         [(b,o,i+1) for b,o in (updates,updates[::-1])
                          for i in range(index[b,b]["steps"])])
        self.assertEqual([(r["base"],r["other"],r["prefix"]) for r in data["handoffs"]],
                         [(b,o,i) for b,o in (updates,updates[::-1])
                          for i in range(index[b,b]["steps"]+1)])
        for r in data["handoffs"]:
            k = r["prefix"]
            self.assertGreaterEqual(r["steps"], k)
            if k in (0,index[r["base"],r["base"]]["steps"]):
                same = r["base"] if k else r["other"]
                self.assertEqual(r["trajectory"],index[same,same]["trajectory"])
        for r in data["switches"]:
            self.assertGreaterEqual(r["steps"], r["decision"])
            if r["old"] == r["new"]:
                self.assertEqual(r["score"], index[r["base"],r["base"]]["score"])


if __name__ == "__main__":
    unittest.main()
