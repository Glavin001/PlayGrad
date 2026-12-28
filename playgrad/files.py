import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def inventory(upstream="upstream", check="locks/inventory.json"):
    import yaml
    k = Path(upstream) / "Kinetix"
    p = Path(upstream) / "Player-1/player1/gym"
    levels = yaml.safe_load((k / "configs/eval/eval_all.yaml").read_text())["eval_levels"]
    games = read(p / "collection.json")["games"]
    if len(set(levels)) != 74 or len(levels) != 74 or len(games) != 16 or len({g["game_id"] for g in games}) != 16:
        raise ValueError("unexpected suite membership")
    root = k / "kinetix/levels"
    files = {str(f.relative_to(root)): sha(f) for f in sorted(root.rglob("*.json"))}
    expected = {s + ".json" for s in levels}
    if expected - files.keys():
        raise ValueError(sorted(expected - files.keys()))
    manifest = dict(kinetix=levels, level_files=files, extra=sorted(files.keys()-expected),
                    player1=games)
    if check:
        if read(check) != manifest:
            raise ValueError("source inventory drift")
    return manifest
