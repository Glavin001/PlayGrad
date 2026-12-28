"""Build a self-contained scrubber from original-game evaluations and learner measurements."""
from pathlib import Path
import json

from playgrad.files import read


def dataset(root=Path("reports/critic-audit")):
    scored = read(root/"dense.json")["stages"]
    logged = read(root/"metrics.json")["replay"]["trace"]
    reg = read(root/"regression.json")["rows"]
    if len(scored)!=257 or len(logged)!=256 or len(reg)!=256:
        raise ValueError("Incomplete experiment")
    data = []
    for i,stage in enumerate(scored):
        t,r = (logged[i-1], reg[i-1]) if i else ({},{})
        if stage["update"]!=i or t.get("update",0)!=i or r.get("update",0)!=i:
            raise ValueError("Checkpoint alignment error")
        s = stage["fresh"]
        rows = sorted(s["rows"],key=lambda x:x["gap"])
        if len(rows)!=32 or sum(row["success"] for row in rows)!=s["successes"]:
            raise ValueError("Invalid fresh results")
        data.append(dict(wins=s["successes"], gaps=[round(row["gap"],4) for row in rows],
            events=[row["event"] for row in rows],score=s["average_score"],
            effort=s["average_effort"],thrust=sum(row["opening_thrust"] for row in rows)/32,
            sat=sum(abs(row["opening_raw"])>=1 for row in rows),fit=t.get("fit"),
            age=t.get("early_decisions"),starts=t.get("starts"),train=t.get("wins"),
            norm=r.get("normalization_delta"),weight=r.get("weights_delta"),
            gradients=t.get("regression_gradient_l2",[])))
    return data


def build(data,path):
    template = Path(__file__).with_suffix(".html").read_text()
    path.write_text(template.replace("/*DATA*/",json.dumps(data,allow_nan=False,separators=(",",":"))))


if __name__=="__main__":
    build(dataset(),Path("reports/critic.html"))
