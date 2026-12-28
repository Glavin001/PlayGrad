"""Small, serial CPU probe. Only the oracle subprocess imports upstream Kinetix."""
import os
from pathlib import Path
import subprocess
import sys

from playgrad.files import read, write

ROOT = Path("runs/procedural")
OPS = ("gravity remove_thruster remove_joint remove add attach add_thruster fixture "
       "role position size rotation permute random").split()
CASES = {
    "empty": ("dummy", "s", []),
    "list": ("list", "l", []),
    "mutate": ("list", "s", OPS),
    **{size: ("random", size, []) for size in "sml"},
    "locomotion": ("locomotion", "s", []),
    "all": ("random_all", "l", []),
}


def generate():
    import jax
    from playgrad.procedural.worker import generate
    h4 = read("fixtures/h4-scene.json")
    for name, (mode, size, ops) in CASES.items():
        rows = [generate(jax.random.PRNGKey(i), mode, size, [h4], ops) for i in range(17, 21)]
        write(ROOT/f"{name}.json", rows)


def oracle():
    import jax
    from kinetix.environment.ued import ued
    from playgrad.procedural.worker import pack
    # Serialize independent original states through the same portable scene schema.
    params = ued.EnvParams()
    fixed = ued.static_env_params_from_size("s")
    fn = ued.make_reset_fn_sample_kinetix_level(params, fixed, ued.UEDParams())
    scenes = [pack(fn(jax.random.PRNGKey(seed)), params, fixed) for seed in range(17, 25)]
    write(ROOT/"oracle.json", scenes)


def summary(scene):
    state = scene["env_state"]
    return {k: sum(b["active"] for b in state[k]) for k in ("polygon", "circle", "joint", "thruster")}


def measure():
    from nablaengine.model.capability import check_forest
    from playgrad.levels import Level, rollout
    levels = {}
    for name in CASES:
        levels[name] = []
        for row in read(ROOT/f"{name}.json"):
            scene = row["scene"]
            record = dict(seed=row["key"][1], source=row["source"], active=summary(scene),
                          compiled=False, executed=False, forest=False)
            levels[name].append(record)
            try:
                level = Level(name, scene=scene)
                record.update(compiled=True, active_dofs=level.model.nv, meshes=level.model.nmesh)
                record["trace"] = rollout(level, [.5]*6)
                record["executed"] = True
                if level.model.nv:
                    status = check_forest(level.model, foot_pairs=[])
                    record.update(forest=status.ok(), errors=[str(err) for err in status.errors()])
                else:
                    record["forest"] = None
                    record["reason"] = "No dynamic bodies in empty debug world"
            except Exception as exc:
                record["failure"] = repr(exc)
    rows = sum(levels.values(), [])
    stats = dict(attempted=len(rows), compiled=sum(r["compiled"] for r in rows),
                 executed=sum(r["executed"] for r in rows), failed=sum("failure" in r for r in rows),
                 forest_supported=sum(r["forest"] is True for r in rows),
                 forest_not_applicable=sum(r["forest"] is None for r in rows))
    original = read(ROOT/"oracle.json")
    equal = [item["scene"] == ref for item, ref in zip(read(ROOT/"s.json"), original[:4], strict=True)]
    report = dict(cpu="MuJoCo", gpu_verified=False, mutations=OPS, steps=8, action=[.5]*6,
                  summary=stats, levels=levels, small_oracle=dict(
                      seeds=[17, 18, 19, 20], exact_portable_scene_match=equal,
                      independent_original_seeds=[21, 22, 23, 24],
                      independent_original_counts=list(map(summary, original[4:]))))
    write("reports/procedural.json", report)
    print(stats, "small exact parity", equal)
    if stats["failed"] or not all(equal):
        raise SystemExit(1)


if __name__ == "__main__":
    if "--generate" in sys.argv:
        generate()
    elif "--oracle" in sys.argv:
        oracle()
    else:
        cmd = [".venv-kinetix/bin/python", __file__]
        if "--reuse" not in sys.argv:
            subprocess.run(cmd+["--generate"], env=dict(os.environ, PYTHONPATH="/work"), check=True)
        subprocess.run(cmd+["--oracle"], env=dict(os.environ, PYTHONPATH="/work:/work/upstream/Kinetix"), check=True)
        measure()
