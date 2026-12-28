"""Re-score a separate planar candidate on the locked short original-runtime panel."""
from pathlib import Path
import time

from playgrad.files import read, sha, write
from playgrad.planar import PlanarLevel
from scripts import kinetix_matrix as matrix


def main():
    root = Path("runs/planar-matrix")
    root.mkdir(parents=True, exist_ok=True)
    native = root / "native"
    if not native.exists():
        native.symlink_to("../kinetix-matrix/native", target_is_directory=True)
    matrix.Level = PlanarLevel
    baseline = read("reports/kinetix_matrix.json")
    if baseline["scripts_sha256"] != sha("scripts/kinetix_matrix_cases.py"):
        raise ValueError("Control schedule changed")
    levels, inputs, failures = {}, {}, []
    sources = {path: sha(path) for path in ("playgrad/planar.py", "playgrad/planar_kernels.py",
        "playgrad/levels.py", "scripts/kinetix_matrix.py", "scripts/planar_matrix.py")}
    start = time.monotonic()
    for name in read("locks/inventory.json")["kinetix"]:
        inputs[name] = sha(native / (name + ".npz"))
        row, repro = matrix.analyze(name, root)
        levels[name] = row
        if not row["passes_measured_gates"]:
            failures.append(repro)
        print(name, row["passes_measured_gates"], flush=True)
    summary = matrix.summarize(levels)
    print(summary)
    if failures:
        write("reports/planar/repro.json", failures)
    if not all(sha(path) == digest for path, digest in sources.items()):
        raise ValueError("Runner changed during evaluation")
    write("reports/planar/short.json", dict(levels=levels, summary=summary, inputs=inputs,
          backend=PlanarLevel.backend, sources=sources, thresholds=matrix.LIMITS,
          schedule=baseline["scripts_sha256"], seconds=time.monotonic()-start,
          baseline=sha("reports/kinetix_matrix.json"), gpu_verified=False))


if __name__ == "__main__":
    main()
