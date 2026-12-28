import math

import jax
import jax.numpy as jnp
import pytest

from playgrad import aim2d
from playgrad.files import read


def test_browser_aim2d():
    for case in read("fixtures/aim2d.json"):
        s = aim2d.reset(case["seed"], case["difficulty"])
        assert s["bays"] == [[b[k] for k in ("x", "y", "w", "h")] for b in case["bays"]]
        for row in case["rows"]:
            if row["action"]:
                s = aim2d.step(s, row["action"])
            for field in ("reward", "score", "shots", "hits", "ticks"):
                assert s[field] == pytest.approx(row[field], abs=1e-8)
            target = row["target"]
            assert s["target_id"] == target["id"]
            assert s["radius"] == target["radius"]
            assert s["velocity"] == pytest.approx([target["vx"], target["vy"]])
            assert [math.floor(x+.5) for x in s["target"]] == [target["x"], target["y"]]
            assert [math.floor(x+.5) for x in s["cursor"]] == row["cursor"]


def test_precision_gradient_and_bounds():
    with jax.enable_x64():
        s = aim2d.arrays(aim2d.reset())
        def score(x):
            return aim2d.advance(s, jnp.array([x, 0.]), jnp.int32(1))["reward"]
        grad = jax.grad(score)(0.)
        assert abs(grad) > .0001
        assert grad == pytest.approx((score(.001)-score(-.001))/.002)
    with pytest.raises(ValueError):
        aim2d.step(aim2d.reset(), [1001, 0, 1])


def test_bounce_and_hit_boundary():
    s = aim2d.reset(11, 5)
    bay = s["bays"][s["bay"]]
    edge = bay[0]+bay[2]-s["radius"]-6
    s["target"][0] = edge
    speed = abs(s["velocity"][0])
    s["velocity"][0] = speed
    reflected = aim2d.step(s, [0, 0, 0])
    assert reflected["target"][0] == pytest.approx(edge - 11*speed)
    assert reflected["velocity"][0] == -speed
    assert s["target"][0] == edge
    s["cursor"] = [edge - s["radius"], s["target"][1]]
    assert aim2d.step(s, [0, 0, 1])["reward"] == 1.0
    assert aim2d.step(s, [-.001, 0, 1])["reward"] == 0.


def test_browser_json_integers():
    s = aim2d.reset()
    normalized = jax.tree.map(lambda x: int(x) if type(x) is float and x.is_integer() else x, s)
    assert aim2d.step(normalized, [0, 0, 1]) == aim2d.step(s, [0, 0, 1])
