"""Only what makes an answer right is stated. Every right answer has to be left alone, whoever found it."""
import random

import pytest

import behaviorgrad as bg
from behaviorgrad.programs.detour import above, below, detour


def questions(n, seed=0):
    rng = random.Random(seed)
    return [{k: detour.kinds[k].draw(rng) for k in detour.question} for _ in range(n)]


def right(q, path):
    """The same two conditions, written again without the language and with many points along the path."""
    points, long, near = [(-1, 0), *zip(path[::2], path[1::2]), (1, 0)], 0, 9
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        long += ((ax - bx) ** 2 + (ay - by) ** 2) ** .5
        for i in range(201):
            t = i / 200
            near = min(near, ((ax + t * (bx - ax) - q["rock"][0]) ** 2 + (ay + t * (by - ay) - q["rock"][1]) ** 2) ** .5)
    return near >= q["size"] and long <= 2.6, min(abs(near - q["size"]), abs(long - 2.6))


def test_the_conditions_are_the_judge():
    rng, seen = random.Random(1), set()
    for q in questions(300):
        path = rng.choice((above, below))(**q)
        path = [v + rng.uniform(-.1, .1) for v in path]
        truth, clear = right(q, path)
        if clear > 1e-3:
            assert (bg.missing(detour, **q, path=path) == []) == truth
            seen.add(truth)
    assert seen == {True, False}


def test_it_says_what_is_missing_and_by_how_much():
    straight, = {str(m) for m in bg.missing(detour, rock=[0, 0], size=.3, path=[-.5, 0, 0, 0, .5, 0])}
    assert straight == "the path touches the rock, 0.3 short"
    assert [m.what for m in bg.missing(detour, rock=[0, .4], size=.2, path=[-1, -1, 1, 1, -1, -1])][-1] == "the path is too long"
    with pytest.raises(TypeError, match="after a"):
        @bg.check
        def nothing(x: bg.Real(0, 1)): bg.need(x > 0)


def test_a_right_answer_is_never_pushed():
    """Neither towards the author's way nor anywhere else. A wrong answer always is."""
    jax, jnp = pytest.importorskip("jax"), pytest.importorskip("jax.numpy")
    from behaviorgrad.batch import _choose
    from behaviorgrad.check import distance
    from behaviorgrad.number import every
    far = jax.jit(jax.value_and_grad(lambda path, q: _choose(every(lambda: distance(detour, q | dict(path=path))), lambda p: p.result)))
    rng = random.Random(2)
    for q in questions(150):
        path = [v + rng.uniform(-.1, .1) for v in rng.choice((above, below))(**q)]
        value, push = far(jnp.array(path), {k: jnp.array(v) for k, v in q.items()})
        if right(q, path)[1] > 1e-3:
            assert (value == 0 and not push.any()) if not bg.missing(detour, **q, path=path) else (value > 0 and push.any())


def test_students_get_past_a_method_that_only_works_sometimes():
    """The author always passes above, which is right for 7 of 10 rocks. Copying it stays there. With the conditions as judge a student finds the other side."""
    pytest.importorskip("jax")
    copy, free = (bg.teach(detour, ways=[above], guide=g, budget=100_000) for g in ("method", "relax"))
    ways = dict(above=above, below=below)
    assert sum(not bg.missing(detour, **q, path=above(**q)) for q in questions(300)) / 300 < .8 > copy.wins and free.wins > .88
    assert bg.follows(detour, copy.choose, ways).like["below"] == 0
    found = [free.choose(**q)["path"][3] < q["rock"][1] for q in questions(100, 3)]
    assert 20 < sum(found) < 80  # both sides


def test_which_way_does_it_follow():
    ways = dict(above=above, below=below)
    assert bg.follows(detour, above, ways).like["below"] == 0 == bg.follows(detour, above, ways).own
    from behaviorgrad.programs.sorting import Sort4
    t = bg.task(Sort4)
    best = iter(bg.solve(Sort4).way(t.start()))
    assert bg.follows(Sort4, t.coach, dict(bubble=t.coach), 1).like == {"bubble": 1}
    seen = bg.follows(Sort4, lambda s: next(best), dict(bubble=t.coach), 1)
    assert seen.right == seen.own == 1
