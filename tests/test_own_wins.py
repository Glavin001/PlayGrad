"""The memory of the learner's own wins, on made-up games: a state is (game number, clock), so every stored state shows where it came from."""
import jax
import jax.numpy as jnp
import numpy as np

from playgrad.stability import own_wins as ow

H, LIMIT = 8, 256


def play(ends, n, windows, ages=None):
    """ends(game, serial) -> (decisions until the end, won?, clock at the start). Returns the memory and the true list of won games."""
    rng_serial = np.zeros(n, int)
    clock = np.zeros(n, int) if ages is None else np.array(ages)
    plan = [list(ends(i, 0)) for i in range(n)]
    ident = lambda i: i * 1000 + rng_serial[i]  # noqa: E731
    rows = lambda: dict(t=jnp.array(clock), who=jnp.array([ident(i) for i in range(n)]), aux=dict(x=jnp.array(clock, jnp.float32)[:, None]))  # noqa: E731
    s, update, truth = None, jax.jit(ow.update, static_argnums=5), []
    for _ in range(windows):
        start = rows()
        s = ow.init(start, LIMIT, H) if s is None else s
        done, term, r = np.zeros((H, n), bool), np.zeros((H, n), bool), np.zeros((H, n), np.float32)
        for t in range(H):
            for i in range(n):
                clock[i] += 1
                plan[i][0] -= 1
                if plan[i][0] == 0:
                    done[t, i], term[t, i], r[t, i] = True, plan[i][1] != 0, plan[i][1]
                    truth.append((ident(i), plan[i][1], plan[i][2]))
                    rng_serial[i] += 1
                    plan[i] = list(ends(i, rng_serial[i]))
                    clock[i] = plan[i][2]
        s = update(s, start, jnp.array(done), jnp.array(term), jnp.array(r), H)
    return s, truth


def test_only_own_wins_from_the_normal_start_are_kept_whole():
    rng = np.random.default_rng(0)

    def ends(i, k):  # a third won, a third lost, the rest time out. Some begin late, as games along an old win do
        late = int(rng.integers(40, 150)) if k and rng.random() < .3 else 0  # the first games start normally
        return int(rng.integers(30, 100)), [1, -1, 0][rng.integers(3)], late
    s, truth = play(ends, 24, 150)
    own = [w for w, won, late in truth if won == 1 and not late]
    assert int(s["count"]) == len(own) > ow.WINS  # wraps round
    kept = {int(np.asarray(s["won"]["who"])[0, g]): g for g in range(ow.WINS)}
    assert set(kept) == set(own[-ow.WINS:]) or len(set(kept) - set(own[-ow.WINS - 24:])) == 0
    for who, g in kept.items():
        m = int(s["won_length"][g])
        clocks = np.asarray(s["won"]["t"])[:m, g]
        assert (np.asarray(s["won"]["who"])[:m, g] == who).all()  # one game, not two mixed
        assert clocks[0] <= H and (np.diff(clocks) == H).all()    # from its start to its end without a gap
        assert (np.asarray(s["won"]["aux"]["x"])[:m, g, 0] == clocks).all()


def test_nothing_changes_before_a_win_and_half_after():
    s, _ = play(lambda i, k: (50, [-1, 0][k % 2], 0), 8, 40)
    assert int(s["count"]) == 0 and not ow.pick(s, jax.random.PRNGKey(0), 4096)[1].any()
    s, truth = play(lambda i, k: (50 + i, 1 if i == 3 else 0, 0), 8, 40)
    rows, use = ow.pick(s, jax.random.PRNGKey(0), 4096)
    assert .46 < float(use.mean()) < .54
    who, t = np.asarray(rows["who"]), np.asarray(rows["t"])
    assert set(who // 1000) == {3} and t.max() <= 53 and set(who) == {w for w, won, _ in truth if won == 1}
    assert len(np.unique(t)) > 5 and (np.asarray(rows["aux"]["x"])[:, 0] == t).all()


def test_more_wins_at_once_than_fit():
    s, _ = play(lambda i, k: (8, 1, 0), 40, 1)
    assert int(s["count"]) == ow.PER_UPDATE and int((s["won_length"] > 0).sum()) == ow.PER_UPDATE
