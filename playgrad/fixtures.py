import os
import random
import subprocess
from pathlib import Path

from .files import inventory, sha, write


def models(out):
    from .physics import Thrust, xml
    sim = Thrust()
    (out / "h4.xml").write_text(xml(sim.scene))
    write(out / "h4-reset.json", sim.reset())
    write(out / "h4-scene.json", sim.scene)
    # Only initial positions vary, so all 100 share the exact same compiled model.
    variants = []
    for seed in range(100):
        gap = random.Random(seed).uniform(.55, 1.55)
        variants.append(dict(seed=seed, gap=gap, model_sha256=sha(out/"h4.xml"),
                             reset=sim.reset(gap)))
    write(out / "variants.json", variants)
    write(out / "probes.json", dict(
        smooth=dict(substeps=2, binding=4, strength=.25, dx_da=-10*3/3600),
        contact=dict(action=[0, 0, 0, 0, .25, 0], event=1, decision=26),
        train_variant=0))


def hashes(out):
    return {p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".xml", ".json", ".npz")
            and p.name != "hashes.json"}


def generate(out):
    inventory()
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    failures = []
    for role, upstream, script in [("kinetix", "Kinetix", "export_kinetix"), ("player", "Player-1", "player"),
                                   ("player", "Player-1", "export_aim2d")]:
        env = dict(os.environ, PYTHONPATH=f"/work:/work/upstream/{upstream}")
        rc = subprocess.call([f".venv-{role}/bin/python", f"reference/{script}.py", out], env=env)
        if rc:
            failures.append(role)
    if failures:
        raise RuntimeError(f"check reference results for {failures}")
    models(out)
    write(out / "hashes.json", hashes(out))
