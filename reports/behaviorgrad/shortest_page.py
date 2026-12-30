"""The model for the game in docs/demo/shortest-way: one real training of the shortest way, kept at 12 moments.
Run from the repository root:

    export JAX_PLATFORMS=cpu PYTHONPATH=.
    python reports/behaviorgrad/shortest_page.py write     # trains (seed 10, the first of the study in steps.md) and writes students.js
    python reports/behaviorgrad/shortest_page.py check     # compares the page with the Python code. Needs node
    python reports/behaviorgrad/shortest_page.py last      # players who only get a reward for the last number
"""
import base64
import json
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

from behaviorgrad.calculation import compiled
from behaviorgrad.programs import roads
from behaviorgrad.steps import Desk, Plain, alone, teach

PAGE = Path("docs/demo/shortest-way")
SEED, RUNS, STOPS = 10, 10, (0, 10, 30, 60, 100, 200, 300, 500, 1000, 1500, 2000, 3000)
NAMES = ["place", "places", "start", "sharp", "table", "tables", *(f"calculate{i}" for i in range(6)), *(f"choose{i}" for i in range(4))]


def flat(p):
    """The numbers inside the student in the order of NAMES. It has one line of code, so the first axis goes"""
    nets = [v for part in ("calculate", "choose") for layer in p[part] for v in layer]
    return [np.asarray(v, np.float32).reshape(-1) for v in [p[k] for k in NAMES[:6]] + nets]


def trained():
    return teach(roads.shortest, compiled(roads.shortest).draw(np.random.default_rng(SEED), RUNS), SEED, stops=STOPS, student=Plain, simple=False)


def off(t, x, f=None):
    """How far off the answers are on average, and how large the right ones are"""
    right = np.asarray(compiled(f or roads.shortest).results(x))
    return dict(off=float(np.abs(np.asarray(t.on(x, f)) - right).mean()), right=float(right.mean()))


def write():
    t = trained()
    assert t.desk.tables[0].startswith("first") and t.desk.tables[1:] == ["slow", "none"]
    rng, tests = np.random.default_rng(10 ** 6 + SEED), 1000  # the test maps of the study
    x, large = compiled(roads.shortest).draw(rng, tests), compiled(roads.ways(10)).draw(np.random.default_rng(10 ** 6 + SEED), tests)
    stages = []
    for n, p in t.kept:
        now = t._replace(params=p)
        stages.append(dict(rounds=n, off=off(now, x)["off"], larger=off(now, large, roads.ways(10))["off"], weights=base64.b64encode(np.concatenate(flat(p)).tobytes()).decode()))
    right = np.asarray(compiled(roads.shortest).results(x))
    draw = lambda low, high, places=7: np.random.default_rng(5).uniform(low, high, (1000, places * (places - 1) // 2)).astype(np.float32)
    tries = [dict(low=low, high=high, places=7, **off(t, draw(low, high))) for low, high in ((1, 5), (1, 10), (1, 20), (10, 50))]
    tries += [dict(low=1, high=5, places=n, **off(t, draw(1, 5, n), roads.ways(n))) for n in (3, 5, 10)]
    data = dict(shapes=[[k, v.size] for k, v in zip(NAMES, flat(t.params))], sizes={k: np.asarray(v)[0].tolist() for k, v in t.student.sizes.items()}, stages=stages, tries=tries,
                same=float(np.abs(right - right.mean()).mean()))
    text = json.dumps(data).replace('{"rounds"', '\n{"rounds"')
    (PAGE / "students.js").write_text(f"// Written by reports/behaviorgrad/shortest_page.py: the model at {len(STOPS)} moments of one training. weights: its numbers as 32-bit floats\nconst STUDENT = {text};\n")
    error, spread = t.error(seed=SEED)
    print(f"error {error / spread:.4f}, in the study 0.0046. {sum(v.size for v in flat(t.params)):,} numbers")
    for s in stages:
        print(f"{s['rounds']:>6,} rounds: off by {s['off']:.3f}, with 10 places {s['larger']:.3f}")
    print(f"always the same answer: off by {data['same']:.2f}")
    for s in tries:
        print(s)


def check(games=200):
    """Program, model and rewards, once in Python and once as in the page"""
    t, worst = trained(), {}
    cases, answers = [], {}
    for places in (3, 7, 10):
        f = roads.ways(places) if places != 7 else roads.shortest
        x, d = compiled(f).draw(np.random.default_rng(77), games), Desk(f, like=t.desk)
        play = jax.jit(jax.vmap(lambda p, x: alone(t.student, p, d.parts, d.memory(x)), (None, 0)))
        cases.append(dict(places=places, numbers=x.tolist()))
        answers[places] = dict(right=np.asarray(compiled(f).results(x)).tolist(), model=[np.asarray(play(p, x)[1][:, -1 - places:-1]).tolist() for _, p in t.kept])
    # reward for pointing at box k: the student's own formula, with a student that points at k for every question
    q, student = t.desk.parts, t.student
    index, table = np.asarray(q["index"]), np.asarray(q["table"])

    @jax.jit
    def pointing(place, which):
        p = jax.tree.map(jnp.zeros_like, t.params)
        p["start"], p["table"] = p["start"] + place, p["table"] + which
        return student.look(p, q)[:, 0, 0]  # log odds of every box, for every turn
    rewards = np.stack([np.asarray(pointing(index[k], table[k])) for k in range(28)], 1)   # [turn, pointed at, right box]
    script = """
const fs = require('fs'), vm = require('vm');
vm.runInThisContext(fs.readFileSync(process.argv[1] + '/students.js', 'utf8') + fs.readFileSync(process.argv[1] + '/game.js', 'utf8') + ';globalThis.STUDENT = STUDENT; globalThis.Game = Game');
const cases = JSON.parse(fs.readFileSync(0, "utf8")), out = {games: {}, pointing: []};
let seed = 1;
const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
for (const {places: n, numbers} of cases) out.games[n] = {
  right: numbers.map(x => Game.right(n, x).answer), every: numbers.map(x => Game.everyWay(n, x).long),
  model: STUDENT.stages.map(s => numbers.map(x => [0, ...Game.model(s, n, x).turns.map(t => t.writes)]))};
for (let t = 1; t < 7; t++) out.pointing.push(Array.from({length: 28}, (_, goal) => Game.sees(7, t)[goal] ? Game.pointing(7, t, goal) : null));
out.hills = STUDENT.stages.map(s => Game.hill(s, ...Game.two(s)));
// a player who only gets rewards, from random starts
let steps = 0, wrong = 0, most = 0;
for (const {places: n, numbers} of cases) for (const x of numbers.slice(0, 100)) Game.right(n, x).turns.forEach(({options, pick}, i) => {
  const t = i + 1, open = Game.sees(n, t).flatMap((v, k) => v ? [k] : []);
  options.forEach(o => {
    for (const goal of o.open) { const way = Game.walk(Game.pointing(n, t, goal), k => Game.next(n, t, k), open[Math.floor(random() * open.length)]); steps++; wrong += way.at(-1) !== goal; most = Math.max(most, way.length - 1); }
    const way = Game.slide(v => Game.saying(v, o.gives), random() * 30); steps++; wrong += Math.abs(way.at(-1) - o.gives) > .001;
  });
  const r = Game.picking(options); steps++; wrong += r.indexOf(Math.max(...r)) !== pick;
});
out.blind = {steps, wrong, most};
// one wrong box in a perfect game: does the last number notice?
let same = 0, tried = 0;
for (const x of cases.find(c => c.places === 7).numbers) { const y = Game.right(7, x).answer; for (let t = 1; t < 7; t++) for (let o = 0; o < t; o++) for (const h of [0, 1]) {
  const good = [Game.b(7, o), Game.a(7, o, t)][h], open = Game.sees(7, t).flatMap((v, k) => v && k !== good ? [k] : []); tried++; same += Math.abs(Game.broken(7, x, t, o, h, open[Math.floor(random() * open.length)]) - y) < 1e-9; } }
out.unnoticed = same / tried;
console.log(JSON.stringify(out));
"""
    page = json.loads(subprocess.run(["node", "-e", script, str(PAGE)], input=json.dumps(cases), capture_output=True, text=True, check=True).stdout)
    for places, a in answers.items():
        b = page["games"][str(places)]
        worst[f"{places} places: program"] = np.abs(np.array(a["right"]) - b["right"]).max()
        worst[f"{places} places: program against all ways"] = np.abs(np.array(b["every"]) - b["right"]).max()
        miss = np.abs(np.array(a["model"]) - np.array(b["model"]))
        worst[f"{places} places: model, every turn of {games} games at {len(STOPS)} moments"] = miss.max()
    miss = 0
    for turn in range(6):
        for goal, mine in enumerate(page["pointing"][turn]):
            if mine is not None:
                see = np.array([v is not None for v in mine])
                own = rewards[turn, :, goal][see]
                miss = max(miss, np.abs(np.array([v for v in mine if v is not None]) - (own - own.max())).max())
    worst["rewards for looking"] = miss
    hills = []
    for _, p in t.kept:
        odds = np.asarray(student.look(p, q))[..., 1, :]
        ok = np.asarray(q["ok"])
        hills.append(np.take_along_axis(odds, np.asarray(q["reads"])[..., 1:], -1)[..., 0][ok].mean())
    worst["reward of the model for finding A"] = np.abs(np.array(hills) - page["hills"]).max()
    for k, v in worst.items():
        print(f"{'ok ' if v < .001 else 'BAD'} {k}: largest difference {v:.1e}")
    print("a player who only gets rewards:", page["blind"], "| one wrong box that the last number does not notice:", round(page["unnoticed"], 3))
    return max(worst.values()) < .001 and not page["blind"]["wrong"]


def last(players=8, tries=30_000, games=10, places=7):
    """Players who search for the right boxes by trying: change one box, keep it if the last numbers of all games are not worse. They calculate and pick without a mistake."""
    n = places * (places - 1) // 2
    at = [(i, j) for i in range(places) for j in range(i + 1, places)]
    options = [(t, o) for t in range(1, places) for o in range(t)]
    right = np.array([[n + o, at.index((o, t))] for t, o in options])
    km, turn = np.array([(t - o) ** .8 for t, o in options]), [[i for i, (t, _) in enumerate(options) if t == u] for u in range(places)]

    def play(x, boxes):
        memory = np.concatenate([x, np.zeros((len(x), places))], 1)
        for t in range(1, places):
            i = turn[t]
            memory[:, n + t] = (memory[:, boxes[i, 0]] + memory[:, boxes[i, 1]] * km[i]).min(1)
        return memory[:, -1]
    share, off = [], []
    for seed in range(players):
        r = np.random.default_rng(seed)
        x, new = r.uniform(1, 5, (games, n)), r.uniform(1, 5, (500, n))
        y, pool = play(x, right), [np.arange(n + t) for t, _ in options]
        boxes = np.array([[r.choice(p), r.choice(p)] for p in pool])
        miss = np.abs(play(x, boxes) - y).mean()
        for _ in range(tries):
            other, i = boxes.copy(), r.integers(len(options))
            other[i, r.integers(2)] = r.choice(pool[i])
            if (now := np.abs(play(x, other) - y).mean()) <= miss:
                boxes, miss = other, now
        share.append(float((boxes == right).mean()))
        off.append(float(np.abs(play(new, boxes) - play(new, right)).mean()))
    print(f"right boxes: {min(share):.0%} to {max(share):.0%}. Off on new games by {min(off):.2f} to {max(off):.2f}")
    return True


if __name__ == "__main__":
    sys.exit(0 if dict(write=write, check=check, last=last)[sys.argv[1]]() in (None, True) else 1)
