"""Reconcile the second panel with all released-protocol measurements except timing."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SERIAL = HERE.parent / "kinetix/random"
GIB = 1 << 30


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def comparison(folder):
    digests = load(SERIAL/"digests.json")
    for key, value in digests.items():
        checked(sha(SERIAL/key) == value, f"Changed primary measurement {key}")
    expected = {Path(k).parent.name for k in digests}
    checked(len(expected) == 6, "Incomplete baseline")
    rows = {}
    for line in (folder/"timing").read_text().splitlines():
        lane, name, start, end, status = line.split()
        start, end = int(start), int(end)
        checked(status == "0" and 0 <= start < end and lane in ("1", "2", "3"), line)
        checked(name in expected and name not in rows, name)
        ref, now = [load(base/name/"result.json") for base in (SERIAL,folder)]
        old, new = [load(base/name/"resources.json") for base in (SERIAL,folder)]
        for key in ("setup_and_sampling_s", "evaluation_s"):
            ref.pop(key)
            now.pop(key)
        checked(ref == now, f"Configuration, score, duration or return mismatch in {name}")
        checked(ref["level_count"] == 512 and ref["attempts_per_level"] == 5, name)
        checked(old["exit_code"] == new["exit_code"] == 0 and
                old["agent"] == new["agent"] == ref["agent"] and
                old["size"] == new["size"] == ref["size"] and
                old["cpu_quota_us"] == new["cpu_quota_us"] and
                old["cpu_period_us"] == new["cpu_period_us"], name)
        checked(0 < new["wall_s"] <= end-start+1 and
                0 < new["memory_peak_bytes"] <= new["memory_limit_bytes"], name)
        rows[name] = dict(lane=int(lane), start=start, end=end, serial=old["wall_s"],
                          parallel=new["wall_s"], wins=ref["results"]["wins"],
                          cores=old["cpu_quota_us"]/old["cpu_period_us"],
                          serial_gib=old["memory_limit_bytes"]/GIB,
                          parallel_gib=new["memory_limit_bytes"]/GIB,
                          peak_gib=new["memory_peak_bytes"]/GIB,
                          result_sha256=sha(folder/name/"result.json"),
                          resources_sha256=sha(folder/name/"resources.json"))
    checked(rows.keys() == expected, "Missing jobs")
    span = max(row["end"] for row in rows.values())
    peak = 0
    for t in range(span):
        running = [r for r in rows.values() if r["start"] <= t < r["end"]]
        checked(len({r["lane"] for r in running}) == len(running), "Overlapping jobs in lane")
        peak = max(peak, len(running))
    checked(peak == 3, "Expected three concurrent jobs")
    # Function rates from https://modal.com/pricing, not sandbox rates.
    core_seconds = sum(r["cores"]*r["serial"] for r in rows.values())
    gib_seconds = sum(r["serial_gib"]*r["serial"] for r in rows.values())
    charge = core_seconds * .0000131 + gib_seconds * .00000222
    serial = sum(r["serial"] for r in rows.values())
    return dict(checked_attempts=6*512*5, start_unix=int((folder/"start").read_text()),
                serial_seconds=serial, parallel_seconds=span, saved_seconds=serial-span,
                measured_speedup=serial/span, parallelism=peak, cases=rows,
                modal_projection=dict(core_seconds=core_seconds, gib_seconds=gib_seconds,
                                      charge_at_serial_speed_usd=charge, measured=False))


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE/"evidence"
    print(json.dumps(comparison(source), sort_keys=True, indent=2))
