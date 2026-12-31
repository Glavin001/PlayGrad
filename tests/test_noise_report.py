from scripts.noise_report import NABLA, PPO, decide


def rows(**games):
    """game = (NablaPO win rates at 0.2 noise, PPO's). None: does not win without noise."""
    return [dict(scene=s, method=m, seed=i, wins={"0.0": float(w is not None), "0.2": w or 0.})
            for s, both in games.items() for m, ws in zip((NABLA, PPO), both) for i, w in enumerate(ws)]


def test_every_branch_of_the_rule():
    fragile, equal_hard, fine, better, few = ([.5] * 3, [.9] * 3), ([.5] * 3, [.6] * 3), ([.98] * 3, [.99] * 3), ([.9] * 3, [.5] * 3), ([.9] * 3, [None, None, .9])
    out = lambda **g: decide(rows(**g))["outcome"]  # noqa: E731
    assert "step 2" in out(a=fragile, b=fragile, c=fine)
    assert out(a=fragile, b=fine, c=fine) == "inconclusive"
    assert "keeping 0.2" in out(a=equal_hard, b=equal_hard, c=fine)
    assert "not a weakness" in out(a=better, b=fine, c=fine, d=few)
    assert out(a=fine, b=few, c=few) == "inconclusive"


def test_a_policy_that_never_wins_is_left_out_and_two_are_enough():
    g = decide(rows(a=([.9, .7, .8], [None, .9, .9])))["games"]["a"]
    assert g["ppo"] == 2 and abs(g["extra"] - 10) < 1e-9 and g["verdict"] == "about equal"
