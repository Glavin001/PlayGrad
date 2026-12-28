"""Read provider billing, emitting rows only for this project's recorded app IDs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import modal


def main():
    runs = Path("/ledger")
    apps = {json.loads(p.read_text())["app"]: p.parent.name for p in runs.glob("*/app.json")}
    if not apps:
        return
    started = min(json.loads(p.read_text())["time"] for p in runs.glob("*/reservation.json"))
    now = datetime.now(timezone.utc)
    rows = modal.billing.workspace_billing_report(start=datetime.fromtimestamp(started,timezone.utc),
                                                  end=now, resolution="h")
    results = {key: [] for key in apps.values()}
    for row in rows:
        if row["object_id"] in apps:
            results[apps[row["object_id"]]].append(dict(start=row["interval_start"].isoformat(),
                                                        cost_usd=str(row["cost"])))
    print(json.dumps(dict(as_of=now.isoformat(), hourly_rows=results,
                          coverage="Only complete, posted UTC hours. Missing billing rows are unresolved.")))


if __name__ == "__main__":
    main()
