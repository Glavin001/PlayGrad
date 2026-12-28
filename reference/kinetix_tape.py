"""Score recorded CPU or CUDA substeps with original Kinetix rules and entity observations."""
import argparse
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType, DiscreteActions, MultiDiscreteActions
from kinetix.util.saving import load_from_json_file

from playgrad.files import read
from reference.kinetix_bridge import Oracle, Replay, ReplayPhysics


class EntityPhysics(ReplayPhysics):
    """Preserve the last substep's contacts for the entity renderer."""

    def contacts(self, state, mask):
        def manifold(existing, pairs, a, b, double=False):
            hit = mask[pairs[:, 0] + a, pairs[:, 1] + b]
            # Native attention ORs the two polygon candidates into one pair bit.
            if double:
                hit = jnp.stack([hit, jnp.zeros_like(hit)], -1)
            return existing.replace(active=hit)

        return state.replace(
            acc_rr_manifolds=manifold(state.acc_rr_manifolds, self.poly_poly_pairs, 0, 0, True),
            acc_cr_manifolds=manifold(state.acc_cr_manifolds, self.circle_poly_pairs, self.n, 0),
            acc_cc_manifolds=manifold(state.acc_cc_manifolds, self.circle_circle_pairs, self.n, self.n))

    def step(self, state, params, action):
        nxt, hits = super().step(state, params, action)
        return self.contacts(nxt, state.active_pairs[state.cursor]), hits


class EntityOracle(Oracle):
    def compute_reward_info(self, state, manifolds):
        event, info = super().compute_reward_info(state, manifolds)
        return event, dict(info, hard_event=event)


@lru_cache(maxsize=4)
def make_runner(name):
    if name not in read("locks/inventory.json")["kinetix"]:
        raise ValueError("Expected a pinned Kinetix level")
    base, fixed, params = load_from_json_file(name)
    native = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_ENTITY,
                               None, params, fixed, auto_reset=False)
    physics = EntityPhysics(native.physics_engine, fixed)
    env = EntityOracle(native.action_type, native.observation_type, fixed,
                       physics_engine=physics, auto_reset=False)
    single, multi = DiscreteActions(params, fixed), MultiDiscreteActions(params, fixed)
    n = fixed.num_polygons

    def decision(before, poses, active_pairs, previous, action, discrete, categories, step, distance):
        def place(body, p):
            return body.replace(position=p[:, :2], velocity=p[:, 3:5],
                                rotation=p[:, 2], angular_velocity=p[:, 5])

        start = base.replace(polygon=place(base.polygon, before[:n]), circle=place(base.circle, before[n:]),
                             timestep=step, last_distance=distance)
        start = physics.contacts(start, previous)
        state = Replay(**vars(start), poses=poses, active_pairs=active_pairs, cursor=jnp.int32(0),
                       applied=jnp.zeros(fixed.num_joints + fixed.num_thrusters, jnp.float32))
        initial = env.get_obs(state)
        obs, nxt, reward, done, info = env.step(jax.random.PRNGKey(0), state, action, params)
        # For integer policies check the original action processor against the
        # continuous bindings consumed by the physical backend.
        alternative = jnp.where(discrete >= 0,
            single.process_action(jnp.maximum(discrete, 0), state, fixed),
            jnp.where(categories[0] >= 0, multi.process_action(jnp.maximum(categories, 0), state, fixed),
                      nxt.applied))
        return dict(reward=reward, done=done, success=info["GoalR"], event=info["hard_event"],
                    applied=nxt.applied, action_match=jnp.all(nxt.applied == alternative),
                    steps=nxt.timestep, substeps=nxt.cursor, distance=info["distance"],
                    last_distance=nxt.last_distance,
                    **{"input_obs_"+k: v for k, v in vars(initial).items()},
                    **{"obs_"+k: v for k, v in vars(obs).items()})

    return jax.jit(jax.vmap(decision)), fixed


def replay(tape):
    """One row per source decision. Output entity arrays keep the original field names."""
    run, fixed = make_runner(str(tape["name"]))
    b, n, f = len(tape["step"]), fixed.num_polygons + fixed.num_circles, fixed.frame_skip
    shapes = dict(before=(b, n, 6), poses=(b, f, n, 6), active_pairs=(b, f, n, n), previous=(b, n, n),
                  action=(b, 6), discrete=(b,), multi=(b, 6), step=(b,), distance=(b,))
    if not b or any(tape[k].shape != shape or not np.isfinite(tape[k]).all() for k, shape in shapes.items()):
        raise ValueError("Malformed or nonfinite tape")
    result = jax.device_get(run(*(tape[k] for k in shapes)))
    if not np.all(result["substeps"] == f) or not result["action_match"].all():
        raise ValueError("Native action mapping or substep count mismatch")
    result["input_contacts_known"] = tape["previous_known"]
    result["terminated"] = result["event"] != 0
    result["truncated"] = result["done"] & ~result["terminated"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--also", nargs=2, type=Path, action="append", default=[])
    args = parser.parse_args()
    for source, output in [(args.input, args.output), *args.also]:
        with np.load(source, allow_pickle=False) as data:
            result = replay(dict(data))
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **result)
        print("Native decisions", len(result["reward"]), "wins", int(result["success"].sum()), flush=True)


if __name__ == "__main__":
    main()
