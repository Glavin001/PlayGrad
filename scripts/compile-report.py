"""Record evidence of a local build separately from GPU execution."""
from pathlib import Path
from playgrad.files import sha, write

root = Path("runs/compile")
units = {p.name: sha(p) for p in sorted(root.glob("*.cu"))}
libs = {name: sha(root/name) for name in ("rays.so", "h4.so")}
write("reports/nvcc.json", dict(target="sm_89", host="linux/arm64", compiler=(root/"nvcc.txt").read_text().strip(),
                                units=units, libraries=libs, gpu_verified=False,
                                commands=(root/"compile.sh").read_text().splitlines()))
