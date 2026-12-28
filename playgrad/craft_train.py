"""Imitate one discrete decision, choosing a recipe from a shuffled open book.

Training demonstrations label the requested recipe. A linear ranker learns a
compatibility score for each request and displayed output, with a masked
softmax over visible entries. Opening the book and taking output are scripted.
We evaluate one request per fresh seed, excluding furnace and equipment.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from playgrad import craft
from playgrad.files import write

# Distinct alphabets for instructions and buttons.
REQUESTS = sorted(craft.RECIPES)
BUTTONS = list(craft.RECIPES)
WIDTH = 15


def samples(start, size):
    scenes = []
    seed = start
    while len(scenes) < size:
        scene = craft.reset(seed)
        if scene["grid_size"]:
            scenes.append(scene)
        seed += 1
    return scenes, seed-start


def inputs(scenes):
    rows = []
    for s in scenes:
        buttons = [BUTTONS.index(k) for k in s["book"]]
        rows.append(buttons + [-1]*(WIDTH-len(buttons)))
    return (jnp.asarray([REQUESTS.index(s["request"]) for s in scenes]), jnp.asarray(rows))


def logits(weights, requests, buttons):
    return jnp.where(buttons >= 0, weights[requests[:, None], buttons], -jnp.inf)


@jax.jit
def fit(initial, requests, buttons, labels):
    def loss(w):
        scores = jax.nn.log_softmax(logits(w, requests, buttons))
        return -scores[jnp.arange(len(labels)), labels].mean()

    def update(i, w):
        return w - 10. * jax.grad(loss)(w)

    weights = jax.lax.fori_loop(0, 64, update, initial)
    return weights, loss(initial), loss(weights)


def evaluate(weights, scenes):
    chosen = np.array(jnp.argmax(logits(weights, *inputs(scenes)), axis=1))
    complete, scores = 0, []
    for scene, index in zip(scenes, chosen, strict=True):
        s = craft.step(scene, {"kind": "book_toggle"})
        s = craft.step(s, {"kind": "book_entry", "index": int(index)})
        s = craft.step(s, {"kind": "output"})
        complete += s["completed"]
        scores.append(s["score"])
    return dict(trials=len(scenes), completed=complete,
                success_rate=complete/len(scenes), mean_score=float(np.mean(scores)))


def train(seed, out):
    rng = np.random.default_rng(seed)
    start = int(rng.integers(1, 2**31))
    train_set, scanned = samples(start, 768)
    test_set, held = samples(start + scanned, 128)
    initial = rng.normal(0, .02, (len(REQUESTS), len(BUTTONS))).astype(np.float32)
    labels = jnp.asarray([s["book"].index(s["request"]) for s in train_set])
    weights, before, after = fit(initial, *inputs(train_set), labels)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "policy.npz"
    np.savez(path, weights=np.array(weights), requests=REQUESTS, buttons=BUTTONS)
    with np.load(path, allow_pickle=False) as saved:
        trained = evaluate(jnp.asarray(saved["weights"]), test_set)
    report = dict(seed=seed, method="supervised recipe choice", backend="jax_cpu",
                  scope="first inventory or workbench request, scripted open and take output",
                  parameters=int(weights.size), train_samples=len(train_set),
                  train_seed_start=start, train_seeds_scanned=scanned,
                  eval_seed_start=start+scanned, eval_seeds_scanned=held,
                  initial_loss=float(before), final_loss=float(after),
                  initial=evaluate(jnp.asarray(initial), test_set), trained=trained)
    write(out / "evaluation.json", report)
    print(report)


if __name__ == "__main__":
    train(int(sys.argv[1]), Path(sys.argv[2]))
