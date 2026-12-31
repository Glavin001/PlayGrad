"""Simple rules in place of networks (behaviorgrad/simple.py): what the gradient is good for, and that they are right far beyond the size taught."""
import numpy as np
import pytest

import behaviorgrad as bg
from behaviorgrad import simple, steps
from behaviorgrad.calculation import compiled
from behaviorgrad.programs.natural import addition, matching, matrices, neighbours_names, shortest_if, stock_if, stretch_if

WITHOUT = ("steps", "options", "reads")


def taught(f, runs=50, show=steps.SHOW, **more): return steps.teach(f, compiled(f).draw(np.random.default_rng(0), runs), show=show, **more)


def rules(f, sign=1, runs=50):
    """Only the search for rules, nothing is trained"""
    d = steps.Desk(f)
    gives, slopes, cells, taken, _ = d.steps.values(compiled(f).draw(np.random.default_rng(0), runs))
    memory = np.concatenate([cells, np.zeros((runs, 1), np.float32)], 1)
    use = taken[:, :, None] & np.asarray(d.few["ok"])
    r = simple.Rules(d, use, memory[:, np.asarray(d.few["reads"])], gives, memory[:, d.few["cell"]], None if sign is None else sign * slopes)
    return r, r.left(use)


def sums(t, n, problems=100, seed=1):
    """In which share of the problems is every digit right? The right sums come from Python's own numbers"""
    f, rng = addition(n), np.random.default_rng(seed)
    a, b = rng.integers(0, 10, (2, problems, n))
    b = np.where(rng.random((problems, n)) < .8, 9 - a, b) * (np.arange(problems) % 2)[:, None] + b * (1 - np.arange(problems) % 2)[:, None]  # half of them with long chains of carries
    x = compiled(f).rows([dict(a=p, b=q) for p, q in zip(a.tolist(), b.tolist())])
    carry, memory = (np.asarray(v) for v in t.memory(x, f))
    place = {c.index: i for i, c in enumerate(t.at(f)[0].steps.cells) if c.table.startswith("digits")}
    assert len(place) == n
    said = np.stack([*(memory[:, place[i,]] for i in range(n)), carry], 1)
    right = [[int(d) for d in reversed(str(sum(int("".join(map(str, reversed(v)))) for v in pair)).zfill(n + 1))] for pair in zip(a.tolist(), b.tolist())]
    return (np.abs(said - right) < .5).all(1).mean()


def test_the_gradient_takes_a_sum_apart_that_is_not_straight_as_a_whole():
    rng = np.random.default_rng(0)
    read, told, where = rng.uniform(1, 5, (200, 4)), rng.integers(1, 6, (200, 1)).astype(float), np.zeros((200, 2))
    a, b, c, d = read.T
    gives, there = 2 * a + b / c + d * told[:, 0] + 3, np.ones((200, 4), bool)
    slopes = np.stack([np.full(200, 2.), 1 / c, -b / c ** 2, told[:, 0]], 1)
    found = simple.straight(read, there, gives, told, where, slopes, there)
    assert found.slopes[1] is found.slopes[2] is found.rest is None and not found.done
    slope, _, network, asked = found.lines(told, where)
    assert np.allclose(slope[:, [0, 3]], slopes[:, [0, 3]]) and network[0].tolist() == [False, True, True, False] and asked.all()
    assert simple.straight(read, there, gives, told, where).slopes == [None] * 4  # without the gradient all of it is left to the network
    whole = simple.straight(read, there, gives - b / c, told, where)
    assert whole.done and np.allclose(whole.lines(told, where)[0], slopes * [1, 0, 0, 1], atol=1e-6)


def test_only_the_product_is_left_to_a_network():
    r, left = rules(matrices(4))
    assert [*left.values()] == [["what an option gives"]]
    line = next(i for i, l in enumerate(r.desk.lines) if l in left)
    slopes = r.straight[line][1][0].slopes
    assert [s is None for s in slopes] == [False, False, True, True, True]  # cost + cost + size * size * size
    assert rules(shortest_if(5))[1] == rules(shortest_if(5), None)[1] == {}


def test_a_wrong_gradient_is_not_believed():
    assert rules(stretch_if(6))[1] == {} != rules(stretch_if(6), -1)[1]


@pytest.mark.parametrize("make,small", [(stock_if, 6), (stretch_if, 8), (neighbours_names, 8), (shortest_if, 6), (matching, 4)])
def test_right_in_five_times_the_size(make, small):
    t = taught(make(small))
    assert t.left == {} and t.history == [(0, 0.)]
    off, wide = t.error(make(5 * small), tests=50)
    assert off < 1e-4 * wide


def test_addition_from_three_digits_to_twenty():
    t = taught(addition(3))
    assert sums(t, 3) == sums(t, 20) == 1
    assert sums(taught(addition(3), updates=300, simple=False), 20) < .5  # networks alone read the wrong digits there


def test_one_example_is_enough_with_the_gradient():
    x = np.array([[5, 7, 2, 6, 4, 3]], np.float32)  # 275 + 346, with and without a carry
    with_it, without = (steps.teach(addition(3), x, show=show, updates=50) for show in (steps.SHOW, WITHOUT))
    assert with_it.left == {} and sums(with_it, 20) == 1
    assert without.left


def test_the_student_does_not_look_at_the_right_places(monkeypatch):
    t, f = taught(addition(3)), addition(12)
    x = compiled(f).draw(np.random.default_rng(5), 30)
    before, made = t.memory(x, f)[1], steps.Desk

    def wrong(f, like=None):
        d = made(f, like)
        d.few["reads"] = d.few["reads"] * 0
        return d
    monkeypatch.setattr(steps, "Desk", wrong)
    assert (np.asarray(t.memory(x, f)[1]) == np.asarray(before)).all()


def test_networks_alone_still_learn_the_size_taught():
    off, wide = taught(shortest_if(4), updates=1000, simple=False).error(tests=200)
    assert off < .05 * wide


def test_it_says_when_a_place_is_not_there():
    def last_first(n):
        @bg.rule
        def level(change: bg.Many(bg.Real(-5, 5), n)):
            here = 0
            for i in range(n):
                here = max(0, here + change[n - 1 - i])  # with one size, n - 1 looks like a fixed number
            return here
        return level
    t = taught(last_first(5))
    assert t.error()[0] < 1e-5
    with pytest.raises(ValueError, match="a place that is not there in this size"):
        t.error(last_first(8), tests=5)


def test_bg_teach_uses_them():
    t = bg.teach(stock_if(6), budget=50)
    assert t.error < 1e-5 and t.cost["updates"] == 0
    change = [3, -5, -4, 5, 5, -5, -5, -5, 1, 0, -2, 4]
    assert t.steps.answer(stock_if(12), change=change) == pytest.approx(stock_if(12)(change=change))
