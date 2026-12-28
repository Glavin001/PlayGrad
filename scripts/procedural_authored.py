"""Roundtrip authored resets locally and through the isolated original Kinetix."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from playgrad.files import read, write
from playgrad.procedural import authored as io
from playgrad.procedural.partition import digest, fingerprint

ROOT = Path("upstream/Kinetix/kinetix/levels")
H4 = "s/h4_thrust_aim"
ARM = "m/arm_left"
CHAIN = "l/chain_lander"


def oracle():
    import jax
    import numpy as np
    from kinetix.util.saving import export_env_state_to_json, load_from_json_file

    for case in json.load(sys.stdin):
        directory = Path(case["directory"])
        loaded = load_from_json_file(str(directory / "native.json"))
        output = str(directory / "upstream.json")
        export_env_state_to_json(output, *loaded)
        again = load_from_json_file(output)
        if not jax.tree.all(jax.tree.map(np.array_equal, loaded, again)):
            raise RuntimeError(f"Original Kinetix reset changed after export: {directory.name}")
        if directory.name == "linkage":
            import jax.numpy as jnp
            from kinetix.environment.env import make_kinetix_env
            from kinetix.environment.spaces import ActionType, ObservationType

            initial, fixed, params = loaded
            env = make_kinetix_env(
                ActionType.CONTINUOUS,
                ObservationType.SYMBOLIC_FLAT,
                None,
                params,
                fixed,
                auto_reset=False,
            )
            traces = {}
            for direction in (0.0, 0.75, -0.75):
                state = initial
                score = 0.0
                command = jnp.array([direction, 0.0, 0.0, 0.0, 0.0, 0.0])
                for i in range(24):
                    obs, state, reward, done, info = env.step(
                        jax.random.PRNGKey(i), state, command, params
                    )
                    if not np.isfinite(obs).all() or not np.isfinite(reward):
                        raise FloatingPointError("Invalid linkage transition")
                    score += float(reward)
                    if done:
                        break
                traces[str(direction)] = {
                    "steps": i + 1,
                    "score": score,
                    "event": int(info["GoalR"]) if done else 0,
                }
            write(directory / "traces.json", traces)
        print("Original Kinetix", directory.name, "loaded, exported and reloaded", flush=True)


def changed(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            yield from changed(a.get(k), b.get(k), f"{path}.{k}" if path else k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from changed(x, y, f"{path}[{i}]")
    elif a != b:
        yield {"field": path, "saved": a, "effective": b}


def slots(scene):
    # The upstream export retains slots but has no stable-ID field.
    labels = {}
    for kind in io.KINDS:
        labels[kind] = [row.pop("canonical_id") for row in scene["env_state"][kind]]
    return labels


def outcomes(name, scene):
    from playgrad.levels import Level

    level = Level(name, scene=scene)
    step = level.step(level.reset(), [0.25, -0.3, 0.2, -0.4, 0.8, 0.4])
    return digest([level.xml, level.reset(), step])


def edit_cases():
    from playgrad.procedural.linkage import build

    h4 = io.load(ROOT / (H4 + ".json"))
    arm = io.load(ROOT / (ARM + ".json"))
    chain = io.load(ROOT / (CHAIN + ".json"))
    # Exact binary fractions keep the test independent of float32 quantization.
    yield (
        "thrust",
        H4,
        io.edit(
            h4,
            {"thruster/0": {"power": 0.625, "thruster_binding": 1, "relative_position": [0.0625, 0.0]}},
        ),
    )
    yield (
        "shared-motors",
        ARM,
        io.edit(
            arm, {"joint/0": {"motor_speed": 0.5, "motor_binding": 1}, "joint/1": {"motor_power": 0.375}}
        ),
    )
    ids = {
        k: [r["canonical_id"] for r in rows] for k, rows in chain["env_state"].items() if k in io.KINDS
    }
    order = {k: v[::-1] if k != "polygon" else v[:4] + v[:3:-1] for k, v in ids.items()}
    swapped = io.edit(chain, order=order)
    if io.graph(swapped) != io.graph(chain):
        raise ValueError("Permutation changed canonical graph")
    yield "permuted-chain", CHAIN, swapped
    # The upstream reader overrides these fields. Verify and report each loss.
    special = io.edit(arm, {"joint/0": {"motor_auto": True}, "polygon/4": {"highlighted": True}})
    special["env_state"]["gravity"] = [1.0, -4.0]
    special["env_state"]["collision_matrix"][0][0] = True
    special["static_env_params"].update(screen_dim=[960, 720], downscale=2)
    special["env_params"]["max_timesteps"] = 123
    yield "loader-overrides", ARM, special
    authored = build()
    path = Path("reports/procedural-linkage.json")
    io.save(path, authored)
    yield "linkage", "linkage", authored


def upstream_check(directory):
    cases = []
    results = {}
    for label, name, data in edit_cases():
        dest = directory / label
        source = (
            Path("reports/procedural-linkage.json") if label == "linkage" else ROOT / (name + ".json")
        )
        io.bundle(dest, source, data)
        reloaded = io.restore(dest)
        if reloaded != data or outcomes(name, data) != outcomes(name, reloaded):
            raise ValueError(f"Local roundtrip mismatch on {label}")
        cases.append({"directory": str(dest.resolve())})
        results[label] = {
            "source": name,
            "graph": digest(io.graph(data)),
            "model_reset_step": outcomes(name, reloaded),
        }
    subprocess.run(
        [".venv-kinetix/bin/python", __file__, "--original"],
        check=True,
        env=dict(os.environ, PYTHONPATH="/work:/work/upstream/Kinetix", JAX_PLATFORMS="cpu"),
        input=json.dumps(cases),
        text=True,
    )
    for label, row in results.items():
        dest = directory / label
        local = io.restore(dest)
        actual = io.load(dest / "upstream.json")
        row["settings"] = {
            k: {field: actual[k][field] for field in fields}
            for k, fields in (
                ("env_params", ("dt", "max_timesteps")),
                ("static_env_params", ("screen_dim", "downscale", "frame_skip")),
            )
        }
        row["same_model_reset_step"] = row["model_reset_step"] == outcomes(row["source"], actual)
        row["same_ids"] = slots(local) == slots(actual)
        row["loader_differences"] = list(changed(local, actual))
        row["upstream_reload_equal"] = True
        if label == "linkage":
            from playgrad.procedural.linkage import trace

            row["original"] = read(dest / "traces.json")
            authored = io.restore(dest)
            row["mujoco"] = {str(d): trace(authored, d) for d in (0.0, 0.75, -0.75)}
            row["unique"] = all(
                fingerprint(authored) != fingerprint(io.load(ROOT / (name + ".json")))
                for name in read("locks/inventory.json")["kinetix"]
            )
    return results


def local_check(directory):
    from playgrad.physics import load

    inventory = read("locks/inventory.json")
    observed = read("fixtures/kinetix.json")
    rows = {}
    for name in inventory["kinetix"]:
        source = ROOT / (name + ".json")
        root = directory / name
        meta = io.bundle(root, source)
        if meta["files"]["source.json"] != inventory["level_files"][name + ".json"]:
            raise ValueError(f"Authored input changed: {name}")
        exported = read(root / "native.json")
        exported.pop("playgrad")
        if exported != read(source):
            raise ValueError(f"Raw export mismatch: {name}")
        reset = io.restore(root)
        expected = load(name)
        expected["env_state"]["gravity"] = reset["env_state"]["gravity"]  # load restores what the files have lost
        if outcomes(name, reset) != outcomes(name, expected):
            raise ValueError(f"Native model mismatch: {name}")
        graph = io.graph(reset)
        p, f = reset["env_params"], reset["static_env_params"]
        saved = {
            "frame_skip": f["frame_skip"],
            "limit": p["max_timesteps"],
            "dt": p["dt"],
            "screen": f["screen_dim"],
            "downscale": f["downscale"],
        }
        effective = {k: observed[name][k] for k in saved}
        if saved != effective:
            raise ValueError(f"Effective settings differ on {name}")
        rows[name] = {
            "effective": effective,
            "source_sha256": meta["files"]["source.json"],
            "graph": meta["graph"],
            "active_edges": sum(n["active"] for n in graph.values() if n["kind"] in io.EDGES),
            "inactive_invalid_binding": [
                key
                for key, n in graph.items()
                if n["kind"] == "thruster"
                and not n["active"]
                and n["thruster_binding"] >= reset["static_env_params"]["num_thruster_bindings"]
            ],
        }
    return rows


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        local = local_check(root)
        print(len(local), "authored JSON, graph, Level reset and one-step roundtrips", flush=True)
        checks = upstream_check(root)
    write(
        "reports/procedural-authored.json",
        {
            "raw_export_and_model_equal": len(local),
            "levels": local,
            "isolated_kinetix": checks,
            "original_loader": "kinetix.util.saving.load_from_json_file",
            "original_exporter": "kinetix.util.saving.export_env_state_to_json",
        },
    )
    for label, row in checks.items():
        print(label, len(row["loader_differences"]), "official loader differences")
        if label != "loader-overrides" and (
            row["loader_differences"] or not row["same_model_reset_step"]
        ):
            raise ValueError(f"Unexpected original loader drift: {label}")


if __name__ == "__main__":
    if "--original" in sys.argv:
        oracle()
    else:
        main()
