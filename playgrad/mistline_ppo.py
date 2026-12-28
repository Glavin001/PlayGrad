"""PPO on public RGB. Only the training process receives a scalar reward."""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from playgrad import ppo
from playgrad.visual_loop import INPUT, SHAPE, Actor, forward

OPT = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(0.001))
SIGMA = 0.15
EPOCHS = 4
TURNS = 8
BATCH = 25
UPDATES = 5
RNG_SEED = 402731


def predict(p, x):
    z = jnp.tanh(x @ p["encoder"] + p["bias"])
    return z @ p["head"] + p["offset"]


def sample(params, features, rng):
    y = forward(params, features)[1][0]
    # PPO estimates the probability of the sampled latent action before
    # deterministic clipping and rounding to the public integer command.
    raw = y[:2] + rng.normal(size=2).astype(np.float32) * SIGMA
    click = int(rng.random() < 1 / (1 + np.exp(-float(y[2]))))
    xy = np.rint(np.clip((raw + 1) * 500, 0, 1000)).astype(int)
    return [*xy.tolist(), click], np.float32([*raw, click])


def logp(y, a):
    xy = ppo.gaussian(a[..., :2], y[..., :2], jnp.log(SIGMA))[0]
    return xy + jax.nn.log_sigmoid((2 * a[..., 2] - 1) * y[..., 2])


def loss(p, x, a, old, adv, target):
    lp = logp(predict(p["actor"], x), a)
    policy = ppo.clipped_loss(lp, old, adv, 0.2)
    value = 0.5 * jnp.mean(jnp.square(x @ p["value"] - target))
    return policy + 0.5 * value


@jax.jit
def update(p, opt, x, a, rewards):
    # Each row is an entire independent eight-turn watch.
    baseline = x @ p["value"]
    future = jnp.roll(baseline, -1, axis=1)
    end = jnp.zeros_like(baseline, dtype=bool).at[:, -1].set(True)
    adv, target = ppo.gae(
        rewards.T, baseline.T, future.T, end.T, jnp.zeros_like(end.T), 0.99, 0.95
    )
    old = logp(predict(p["actor"], x), a)
    for _ in range(EPOCHS):
        grad = jax.grad(loss)(p, x, a, old, ppo.standardize(adv.T), target.T)
        delta, opt = OPT.update(grad, opt, p)
        p = optax.apply_updates(p, delta)
    return p, opt


def train(source, output):
    actor = Actor(source, "aim")
    params = {"actor": actor.params, "value": np.zeros(INPUT, np.float32)}
    opt = OPT.init(params)
    rng = np.random.default_rng(RNG_SEED)
    wire = sys.stdin.buffer
    size = int(np.prod(SHAPE["aim"]))
    print("ready", flush=True)
    for i in range(1, UPDATES + 1):
        x = np.empty((BATCH, TURNS, INPUT), np.float32)
        a = np.empty((BATCH, TURNS, 3), np.float32)
        rew = np.empty((BATCH, TURNS), np.float32)
        for ep in range(BATCH):
            if wire.read(1) != b"R":
                raise ValueError("expected reset")
            actor.reset()
            for t in range(TURNS):
                frame = np.frombuffer(wire.read(size), np.uint8).reshape(
                    1, *SHAPE["aim"]
                )
                features = actor.history.encode(frame)
                cmd, latent = sample(params["actor"], features, rng)
                print(json.dumps(cmd), flush=True)
                # The policy has already acted. Only PPO's post-rollout
                # update can use this scalar. No seed or game state arrives.
                reward = wire.read(1)
                if reward not in (b"0", b"1"):
                    raise ValueError("expected a binary reward")
                x[ep, t] = features[0]
                a[ep, t] = latent
                rew[ep, t] = int(reward)
        params, opt = update(params, opt, x, a, rew)
        params = jax.device_get(params)
        if not all(np.isfinite(p).all() for p in jax.tree.leaves(params)):
            raise FloatingPointError("invalid parameter update")
        n = i * BATCH * TURNS
        np.savez(output / f"{n}.npz", **params["actor"])
        print(json.dumps({"decisions": n, "reward": int(rew.sum())}), flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]))
