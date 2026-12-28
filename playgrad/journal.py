"""Local immutable run selection and receipt verification. No network calls."""
from pathlib import Path
import shutil

from .files import read, sha


def matching(plan, ledger, run_id=None):
    """Select by exact plan content. Multiple submissions need an explicit ID."""
    rows = [p.parent for p in Path(ledger).glob("*/reservation.json")
            if (run_id is None or p.parent.name == run_id) and read(p)["plan"] == plan]
    if len(rows) != 1:
        raise ValueError(f"Found {len(rows)} matching submissions. Supply an existing --id for this plan.")
    return rows[0]


def fetch(plan_path, out, run_id=None, ledger=Path("runs/modal-ledger")):
    from scripts.phase2 import summarize
    source = matching(read(plan_path), ledger, run_id)
    if not (source/"receipt.json").is_file():
        raise FileNotFoundError(f"Unresolved {source.name}. Use scripts/modal.sh with --recover --id {source.name}.")
    target = out/source.name
    record = summarize(source, {})
    if target.exists():
        if (sha(source/"receipt.json") != sha(target/"receipt.json") or
                read(target/"reservation.json") != read(source/"reservation.json")):
            raise ValueError("A different submission exists at this destination")
    else:
        if any(p.is_symlink() for p in source.rglob("*")):
            raise ValueError("Run contains symlinks")
        shutil.copytree(source, target)
    summarize(target, {})
    return target, record["status"]


def selection(plan_path, bundle=None):
    """Resolve a validated plan to the inputs used by the isolated host wrapper."""
    from scripts.modal_run import verify
    from .handoff import validate
    plan = read(plan_path)
    choices = [bundle] if bundle else [plan_path.parent/"bundle", Path("runs/gpu-handoff")]
    paths = [p for p in choices if (p/"bundle.json").is_file()
             and sha(p/"bundle.json") == plan["bundle_sha256"]]
    if not paths:
        raise ValueError("Provide --bundle with the matching verified bundle")
    root = paths[0]
    validate(root)
    job = verify(root, plan)
    cache = ("families" if job.get("levels") else
             "edge" if job["check"] == "edge-probe" else job["engine"])
    return root, Path("runs/cache-"+cache)
