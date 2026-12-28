#!/bin/sh
# Extract only fixed collision geometry from default maps. No episode data.
set -eu
python - <<'PY'
from pathlib import Path
from playgrad.files import read

lines = ['"""Default Player-1 arena colliders [x,z,width,depth,height], from check_threed_layouts.sh."""']
for name in ("duel", "duel_precision", "melee_arena", "combat_arena"):
    lines.extend(["", name.upper() + " = ["])
    for entity in read("reports/threed/base_3d_"+name+".json")[0]["entities"]:
        if entity["type"] == "cover":
            box = [entity[key] for key in ("x", "z", "width", "depth", "height")]
            lines.append(f"    {box},")
    lines.append("]")
Path("playgrad/threed/layouts.py").write_text("\n".join(lines)+"\n")
PY
