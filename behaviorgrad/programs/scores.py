"""Programs whose steps read many numbers, with weights that the student is not told (item 2c of docs/roadmap.md).

    best      one total. Every step adds the best of three scores of the same K numbers
    control   the same without anything to find out: all weights are 1 and there is no product. Every option has K numbers of its own, otherwise all three would be equal
    route     three totals, one for each place. Every step picks the best way to each place (the Viterbi algorithm). K has to be 4 or more, so that every product has two numbers

Weights(seed, K) draws the weights so often that every option counts in at least a sixth of the steps.
`right` calculates the same with numpy for many inputs at once, and can add something to a total on the way.
"""
import numpy as np

import behaviorgrad as bg

OPTIONS, SHARE = 3, 1 / 6  # the pass mark of the study asks for a tenth
X = bg.Real(-1, 1)


def spots(n, *more): return [(t, *i) for t in range(n) for i in np.ndindex(*more)]


def best(n, w):
    K = len(w[0])

    @bg.rule
    def best(x: bg.Many(X, over=spots(n, K))):
        total = 0
        for t in range(n):
            total = max(total + sum(w[a][k] * x[t, k] for k in range(K)) + x[t, 0] * x[t, 1] for a in range(3))
        return total
    return best


def best_fine(n, w):
    """The same calculation. Every multiplication and every addition has a name, so it is a step of its own"""
    K = len(w[0])

    @bg.rule
    def best(x: bg.Many(X, over=spots(n, K))):
        total = 0
        for t in range(n):
            both = x[t, 0] * x[t, 1]
            scores = []
            for a in range(3):
                score = total + both
                for k in range(K):
                    part = w[a][k] * x[t, k]
                    score = score + part
                scores.append(score)
            total = max(scores)
        return total
    return best


def control(n, w):
    K = len(w[0])

    @bg.rule
    def control(x: bg.Many(X, over=spots(n, 3, K))):
        total = 0
        for t in range(n):
            total = max(total + sum(x[t, a, k] for k in range(K)) for a in range(3))
        return total
    return control


def control_fine(n, w):
    """The same calculation as control. Every addition has a name, so it is a step of its own"""
    K = len(w[0])

    @bg.rule
    def control(x: bg.Many(X, over=spots(n, 3, K))):
        total = 0
        for t in range(n):
            scores = []
            for a in range(3):
                score = total
                for k in range(K):
                    score = score + x[t, a, k]
                scores.append(score)
            total = max(scores)
        return total
    return control


def route(n, w, go):
    K = len(w[0])

    @bg.rule
    def route(x: bg.Many(X, over=spots(n, K))):
        at = [0, 0, 0]
        for t in range(n):
            at = [max(at[a] + go[a][b] + sum(w[b][k] * x[t, k] for k in range(K)) + x[t, b] * x[t, K - 1 - b] for a in range(3)) for b in range(3)]
        return max(at)
    return route


class Weights:
    """The weights of one seed. They are drawn again until every option counts in at least a sixth of the steps, with 5 and with 25 steps.
    In `best` and `control` the total is part of every option, so which one counts does not depend on it, and the share is the same at every length."""
    def __init__(self, kind, K, seed):
        if kind == "route" and K < 4:
            raise ValueError("route needs 4 numbers or more")
        self.kind, self.K, rng = kind, K, np.random.default_rng([seed, K, sorted(KINDS).index(kind)])
        for self.draws in range(1, 1000):
            # each sum has about the same size for every K, so that the product counts for as much
            self.w = np.ones((OPTIONS, K)) if kind == "control" else (rng.uniform(-1, 1, (OPTIONS, K)) * (3 / K) ** .5).round(4)
            self.go = rng.uniform(-1, 1, (OPTIONS, OPTIONS)).round(4)
            if all(self.share(n).min() >= SHARE for n in (5, 25)):
                break

    def program(self, n, fine=False):
        w, go = self.w.tolist(), self.go.tolist()
        return KINDS[self.kind][fine](n, *((w, go) if self.kind == "route" else (w,)))

    def inputs(self, n): return n * self.K * (OPTIONS if self.kind == "control" else 1)

    def draw(self, rng, n, rows): return rng.uniform(-1, 1, (rows, self.inputs(n))).astype(np.float32)

    def scores(self, x):
        """[run, step, total] what is added at a step, without `go`"""
        x = x.astype(np.float64)
        if self.kind == "control":
            return x.reshape(len(x), -1, OPTIONS, self.K).sum(3)
        x = x.reshape(len(x), -1, self.K)
        s = x @ self.w.T
        return s + (x[..., :1] * x[..., 1:2] if self.kind == "best" else np.stack([x[..., b] * x[..., self.K - 1 - b] for b in range(OPTIONS)], 2))

    def right(self, x, change=None, picks=False):
        """The right results for many rows. change: (step, which total, amount for every row) is added to a total right after that step"""
        s = self.scores(x)
        total, won = np.zeros((len(x), OPTIONS if self.kind == "route" else 1)), np.zeros(OPTIONS)
        for t in range(s.shape[1]):
            if self.kind == "route":  # [row, from, to]
                every = total[:, :, None] + self.go + s[:, t, None]
                won += np.bincount(every.argmax(1).ravel(), minlength=OPTIONS)
                total = every.max(1)
            else:
                won += np.bincount(s[:, t].argmax(1), minlength=OPTIONS)
                total = total + s[:, t].max(1, keepdims=True)
            if change is not None and t == change[0]:
                total[:, change[1]] += change[2]
        return won / won.sum() if picks else total.max(1)

    def share(self, n, rows=2000):
        """How often each option counts"""
        return self.right(self.draw(np.random.default_rng(1), n, max(20, rows * 5 // n)), picks=True)


def route_fine(n, w, go):
    """The same calculation as route. Every multiplication and every addition has a name, so it is a step of its own"""
    K = len(w[0])

    @bg.rule
    def route(x: bg.Many(X, over=spots(n, K))):
        at = [0, 0, 0]
        for t in range(n):
            new = []
            for b in range(3):
                score = x[t, b] * x[t, K - 1 - b]
                for k in range(K):
                    part = w[b][k] * x[t, k]
                    score = score + part
                ways = []
                for a in range(3):
                    way = at[a] + go[a][b]
                    way = way + score
                    ways.append(way)
                new.append(max(ways))
            at = new
        return max(at)
    return route


KINDS = dict(best=(best, best_fine), control=(control, control_fine), route=(route, route_fine))
