"""One isolated JAX stream. Only the --original worker can load Kinetix."""
import argparse
import contextlib
from functools import cache
import json
import sys

import jax

from playgrad.procedural.coverage import describe, raw
from playgrad.procedural.partition import seed_for
from playgrad.procedural.worker import generate, pack

SEQUENCES = [
    ["gravity", "random", "permute"],
    ["remove_thruster", "add_thruster", "position"],
    ["remove_joint", "remove", "attach"],
    ["remove", "add", "role"],
    ["fixture", "size", "rotation"],
]


def oracle(size):
    from kinetix.environment.ued import mutators as m, ued
    from kinetix.environment.utils import permute_state

    p, fixed, u = ued.EnvParams(), ued.static_env_params_from_size(size), ued.UEDParams()
    reset = ued.make_reset_fn_sample_kinetix_level(p, fixed, u)
    operations = {
        "add": m.mutate_add_shape, "attach": m.mutate_add_connected_shape_proper,
        "remove": m.mutate_remove_shape, "remove_joint": m.mutate_remove_joint,
        "role": m.mutate_swap_role, "fixture": m.mutate_toggle_fixture,
        "add_thruster": m.mutate_add_thruster, "remove_thruster": m.mutate_remove_thruster,
        "gravity": m.mutate_change_gravity, "position": m.mutate_change_shape_location,
        "size": m.make_mutate_change_shape_size(p, fixed),
        "rotation": m.make_mutate_change_shape_rotation(p, fixed),
    }
    random = ued.make_mutate_env(fixed, p, u)

    @cache
    def apply(op):
        if op == "random":
            return jax.jit(random)
        if op == "permute":
            return lambda k, s: permute_state(k, s, fixed)
        return jax.jit(lambda k, s: operations[op](k, s, p, fixed, u))

    def sample(key, ops):
        state = reset(key)
        for index, op in enumerate(ops):
            state = apply(op)(jax.random.fold_in(key, index), state)
        return pack(state, p, fixed)

    return sample




def run(args):
    size = args.size
    sample = oracle(size) if args.original else lambda k, ops: generate(k, "random", size, [], ops)["scene"]
    groups = [("train", args.bank), ("dev", args.bank), ("heldout", args.count)]
    if args.original:
        groups = [("oracle", args.count), ("heldout", max(args.mutations, args.paired))]
    for split, count in groups:
        for i in range(count):
            seed = seed_for(size, split, i)
            key = jax.random.PRNGKey(seed)
            for mutate in range(1 + int(split == "heldout" and i < args.mutations)):
                ops = SEQUENCES[i % len(SEQUENCES)] if mutate else []
                row = dict(index=i, split=split, seed=seed, operations=ops)
                try:
                    scene = sample(key, ops)
                    if args.original and split == "oracle":
                        row["features"] = describe(scene)
                    elif args.original:
                        row["hash"] = raw(scene)
                    else:
                        row["scene"] = scene
                    line = json.dumps(row, allow_nan=False, separators=(",", ":"))
                except Exception as exc:
                    row.pop("scene", None)
                    row.pop("features", None)
                    line = json.dumps(dict(row, error=repr(exc)))
                print(line, file=sys.__stdout__)
        print(size, split, count, file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices="sml")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--bank", type=int, default=1000)
    parser.add_argument("--mutations", type=int, default=1000)
    parser.add_argument("--paired", type=int, default=128)
    parser.add_argument("--original", action="store_true")
    with contextlib.redirect_stdout(sys.stderr):
        run(parser.parse_args())
