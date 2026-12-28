"""Keep an outstanding reservation until the last UTC execution hour has posted."""
from datetime import datetime
from pathlib import Path
import sys

from playgrad.files import read, write


def reconcile(raw, ledger):
    holds = {}
    for name, rows in raw["hourly_rows"].items():
        if not rows:
            continue
        folder = ledger/name
        terminal = folder/"terminal.json"
        if not (folder/"receipt.json").exists():
            holds[name] = rows
        elif terminal.is_file():
            job = read(terminal)
            end = job["started_unix"] + job["elapsed_seconds"]
            if max(datetime.fromisoformat(r["start"]).timestamp() for r in rows)+3600 <= end:
                holds[name] = rows
    return {**raw, "partial_hourly_rows": holds,
            "hourly_rows": {k:[] if k in holds else v for k,v in raw["hourly_rows"].items()},
            "coverage": "Hourly rows exclude partial runs, which retain their full reservation. "
                        "Partial posted amounts are retained separately until the last hour posts."}


if __name__ == "__main__":
    result = reconcile(read(sys.argv[1]), Path("runs/modal-ledger"))
    old = read("reports/modal/billing.json")
    for k, rows in old["hourly_rows"].items():
        if any(row not in result["hourly_rows"].get(k,[]) for row in rows):
            raise RuntimeError(f"Lost historical charge for {k}")
    write("reports/modal/billing.json", result)
