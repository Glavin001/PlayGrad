import json
from pathlib import Path

import numpy as np

from reference.heavy_levels import analyze
from scripts.level_check_report import compare, load


def test_three_levels_cannot_be_won_as_shipped():  # gravity 9.81. Kinetix v0.1.0 had saved 0, 1.6 and 4.4 for them
    gaps = {n: analyze(n)["closest_gap"]["solid"] for n in ("l/h8_maze_2", "l/h11_obstacle_avoidance", "l/h16_thruster_goal", "l/h12_platformer_1")}
    assert min(gaps["l/h8_maze_2"], gaps["l/h11_obstacle_avoidance"], gaps["l/h16_thruster_goal"]) > .6
    assert gaps["l/h12_platformer_1"] == 0  # it can touch a platform, so this argument alone does not decide


def test_report_merges_searches_and_skips_failed_ones(tmp_path):
    def write(name, xy=None, **row):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(json.dumps(dict(level="a", tries=1, won=False) | row))
        if xy is not None:
            np.savez(tmp_path / name.replace("json", "npz"), xy=xy)
    path = np.zeros((2, 8, 1, 2))
    write("one/a.json", path, panel=[1, -1], panel_steps=[3, 8])
    write("two/a.json", won=True, decisions=9, commands=[[0]])
    write("two/b.json", won=True, decisions=5, commands=[[1]])
    write("two/c.json", error="x", won=True, decisions=1, commands=[])
    a = load(tmp_path)["a"]
    assert a["decisions"] == 5 and a["tries"] == 3
    np.savez(tmp_path / "far.npz", xy=path + [3, 4])
    c = compare(a, dict(panel=[1, 1], steps=[8, 8], xy=tmp_path / "far.npz"))
    assert c == dict(wins=[1, 2], same_outcome=1, apart_after_5=5., apart_at_end=5.)


def test_paper_results_cover_the_same_levels():
    docs = Path(__file__).parents[1] / "docs"
    paper = json.loads((docs / "paper-ppo.json").read_text())["levels"]
    assert set(paper) == set(json.loads((docs / "level-check.json").read_text())) and len({r["paper_name"] for r in paper.values()}) == 74
    assert all(len(r["solve_rate"]) == 20 and max(filter(None, r["solve_rate"]), default=0) <= 1 for r in paper.values())
    # read by eye from Figure 18: Walker-Hard never won, Thruster-Goal won
    assert max(paper["l/mjc_walker"]["solve_rate"]) == 0 and paper["l/h16_thruster_goal"]["solve_rate"][-1] > .9
