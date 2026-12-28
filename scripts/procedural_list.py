"""Compare mixed list, padding and permutation behavior with the pinned loader."""
import json
import os
import subprocess
import sys

from playgrad.files import write
from playgrad.procedural.coverage import raw
from playgrad.procedural.partition import fingerprint, seed_for


# Include a permutation and an unpermuted copy for each size. The last entry
# uses the largest layout, which the pinned loader also uses for permutation.
LEVELS = ["s/h4_thrust_aim", "s/h4_thrust_aim.permute1", "m/h2_car_right",
          "m/h2_car_right.permute4", "l/h6_lorry", "l/h6_lorry.permute9"]
SEEDS = [seed_for("l", "dev", 100000 + i) for i in range(64)]


def original():
    import jax
    from kinetix.environment.ued import ued
    from playgrad.procedural.worker import pack

    p, fixed = ued.EnvParams(), ued.static_env_params_from_size("l")
    reset = ued.make_reset_fn_list_of_levels(LEVELS, fixed)
    return [raw(pack(reset(jax.random.PRNGKey(seed)), p, fixed)) for seed in SEEDS]


def main():
    from playgrad.procedural.session import Session
    from playgrad.physics import load

    log = {}
    with Session() as session:
        draws = session.sample("list", levels=LEVELS, seeds=SEEDS, log=log)
        reverse = session.sample("list", levels=LEVELS, seeds=SEEDS[::-1])
        if draws != reverse[::-1]:
            raise RuntimeError("List generation depends on batch order")
    path = [".venv-kinetix/bin/python", __file__, "--original"]
    expected = json.loads(subprocess.check_output(path, text=True, env=dict(
        os.environ, PYTHONPATH="/work:/work/upstream/Kinetix")))
    rows = []
    for scene, meta, seed, ref in zip(draws, log["candidates"], SEEDS, expected, strict=True):
        name = LEVELS[meta["source"]]
        physical = fingerprint(load(name.split(".")[0]))
        rows.append(dict(seed=seed, source=name, same_physics=physical == fingerprint(scene),
                         same_slots=ref == raw(scene)))
    passed = (all(row["same_physics"] and row["same_slots"] for row in rows)
              and {row["source"] for row in rows} == set(LEVELS))
    write("reports/procedural-list.json", dict(passed=passed, levels=LEVELS, rows=rows))
    if not passed:
        raise SystemExit("Padded and permuted list mismatch")
    print("Matched", len(rows), "padded list resets")


if __name__ == "__main__":
    if "--original" in sys.argv:
        print(json.dumps(original()))
    else:
        main()
