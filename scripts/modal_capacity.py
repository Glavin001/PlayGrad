"""Read-only reconciliation of the on-disk Modal ledger, including unfinished jobs."""
import argparse
from decimal import Decimal
import json
from pathlib import Path

from scripts.modal_run import MAX_USD, RESERVE, MAX_CONCURRENT

D = Decimal


def reconcile(ledger, report, requested):
    if not 0 <= requested <= MAX_CONCURRENT:
        raise ValueError("Invalid batch size")
    rows = report["hourly_rows"]
    ids = {p.parent.name for p in ledger.glob("*/reservation.json")}
    if set(rows) - ids:
        raise ValueError("Missing reservations for posted rows")
    posted = D(0)
    settled = pending = live = 0
    for name in sorted(ids):
        path = ledger/name
        info = json.loads((path/"reservation.json").read_text())
        if info["reserved_usd"] != RESERVE:
            raise ValueError("Reservation amount changed")
        if not (path/"receipt.json").is_file():
            live += 1
            continue
        if json.loads((path/"receipt.json").read_text()).get("protocol_violation"):
            raise ValueError("Unresolved deadline violation")
        costs = [D(str(item["cost_usd"])) for item in rows.get(name, [])]
        if not costs:
            pending += 1
            continue
        if any(not c.is_finite() or c<0 for c in costs):
            raise ValueError("Invalid posted charge")
        settled += 1
        posted += sum(costs)
    margin = D(".05")*settled
    reserved = D(str(RESERVE))*(pending+live)
    total = posted+margin+reserved
    after = total + D(str(RESERVE))*requested
    return dict(report_time=report["as_of"], jobs=len(ids), billed=settled, awaiting_billing=pending,
                in_flight=live, posted_usd=str(posted), safety_usd=str(margin),
                pending_and_live_usd=str(reserved), committed_usd=str(total), proposed_jobs=requested,
                proposed_total_usd=str(after), limit_usd=MAX_USD, headroom_after_usd=str(MAX_USD-after),
                fits=after<=MAX_USD and live+requested<=MAX_CONCURRENT)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--billing", type=Path, default=Path("reports/modal/billing.json"))
    args=ap.parse_args()
    result=reconcile(Path("runs/modal-ledger"),json.loads(args.billing.read_text()),args.count)
    print(json.dumps(result,indent=2))
    if not result["fits"]:
        raise SystemExit(1)
