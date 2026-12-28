"""Inspect archived feedback arrays only. Run from the checkout root."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from playgrad.files import read, sha
from scripts.family_contacts import arrays, compare, intervals
from scripts.transfer_drift import applied

HERE = Path(__file__).parent
JOB = "transfer-cartpole-001"
GPU = Path("reports/modal") / JOB
ORIGINAL = Path("reports/official/results") / JOB
CONTACTS = Path("reports/official/families/contacts")
SCENE = Path("upstream/Kinetix/kinetix/levels/l/h4_cartpole.json")
UPDATES = (1220, 2440, 24414)
SIMS = ("engine", "original")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def first(mask):
    i = np.flatnonzero(mask)
    return int(i[0] + 1) if len(i) else None


def geometry():
    check(sha(SCENE) == read("locks/inventory.json")["level_files"]["l/h4_cartpole.json"],
          "level changed")
    s = read(SCENE)["env_state"]
    shapes = s["polygon"] + s["circle"]
    dynamic = [i for i, b in enumerate(shapes) if b["active"] and b["inverse_mass"]]
    check(dynamic == [4,5,12,13,14], "body order")
    check({i:b["role"] for i,b in enumerate(shapes) if b["active"] and b["role"]}
          == {0:3, 6:2, 14:1}, "role pairs changed")
    motors = [j for j in s["joint"] if j["active"] and j["motor_on"] and not j["is_fixed_joint"]]
    check([(j["a_index"],j["b_index"],j["motor_binding"]) for j in motors] == [(4,13,0),(4,12,0)]
          and all(j["motor_speed"]*j["motor_power"] and not j.get("motor_auto") for j in motors)
          and not any(t["active"] for t in s["thruster"]), "unexpected actuators")

    def box(b):
        check(b["rotation"] == 0 and not b["inverse_mass"], "expected static rectangle")
        vertices = [[b["position"][k] + v[k] for k in ("0","1")] for v in b["vertices"].values()]
        return np.min(vertices, axis=0).tolist(), np.max(vertices, axis=0).tolist()

    return dict(floor_y=box(shapes[0])[1][1], goal_box=box(shapes[6]), tip_radius=shapes[14]["radius"],
                dynamic=dynamic, active=[0], wheel_ids=[13,12], scene_sha256=sha(SCENE))


def archives(g):
    ids = read(GPU/"receipt.json")["hashes"]
    contacts = read(CONTACTS/(JOB+".json"))
    native = read(ORIGINAL/"native-curve.json")
    feedback = read(GPU/"feedback/result.json")
    gap = read(ORIGINAL/"transfer-gap.json")
    check(contacts["moving_body_ids"] == g["dynamic"] and
          contacts["original"] == sha(ORIGINAL/"native-curve.json") and
          contacts["feedback"] == sha(GPU/"feedback/result.json") == ids["feedback/result.json"]
          and feedback["selection"] == gap["selection"]
          and gap["peak"]["update"] == UPDATES[0] and gap["final"]["update"] == UPDATES[-1],
          "archive mismatch")
    for u in UPDATES:
        c, a, b, r = (next(x for x in table if x["update"] == u)
                      for table in (contacts["rows"], feedback["rows"], native["rows"], gap["curve"]))
        actor = f"bench/ckpt/actor_{u:06d}.npz"
        tape = f"feedback/{u:06d}.npz"
        motion = CONTACTS/JOB/f"{u:06d}.npz"
        check(c["actor"] == r["actor"] == a["actor"] == b["actor"] == ids[actor] == sha(GPU/actor)
              and a["trace"] == ids[tape] and sha(motion) == c["motion_sha256"],
              "wrong actor or tape")
        left = arrays(GPU/tape, a["trace"], a["steps"], feedback=True)
        right = arrays(ORIGINAL/f"{u:06d}/native.npz", b["trajectory"], b["steps"])
        with np.load(motion, allow_pickle=False) as data:
            right.update(data)
        for k, v in compare(left, right).items():
            check(v == c[k], f"archived comparison drift for {k}")
        check(a["event"] == {1:"goal",-1:"hazard"}[left["events"][-1]] and
              a["score"] == left["scores"][-1], "engine end")
        for sim, t, ref in zip(SIMS, (left,right), (a,b)):
            check(ref["event"] == r[sim] and ref["steps"] == r[sim+"_steps"] and
                  ref["score"] == r[sim+"_score"], "outcome drift")
            np.testing.assert_allclose(t["rewards"].astype(float).sum(), ref["score"], atol=5e-6, rtol=0)
            t["u"] = applied(t["actions"], g["active"]).ravel()
            check(float((t["u"]**2).sum()) == r[sim+"_effort"], "applied effort drift")
        yield u, (left,right), c


def episode(t, g, ref):
    u = t["u"]
    q = t["q"].astype(float).reshape(-1, 5, 3)
    v = t["v"].astype(float).reshape(-1, 5, 3)
    angle = np.rad2deg(np.unwrap(q[:,1,2]))
    tip = q[:,-1,:2]
    radius = g["tip_radius"]
    lo, hi = g["goal_box"]
    goal_gap = np.linalg.norm(tip - np.clip(tip, lo, hi), axis=1) - radius
    floor_gap = tip[:,1] - radius - g["floor_y"]
    check((ref["event"] == "goal" and goal_gap[-1] <= 0 < floor_gap[-1]) or
          (ref["event"] == "hazard" and floor_gap[-1] <= 0 < goal_gap[-1]), "end geometry")
    contact = t["contacts"] > 0
    check(contact[-1], "missing terminal contact")
    data = [dict(decision=i, command=float(u[i-1]), contact=int(contact[i-1]),
                 cart_x=float(q[i,0,0]), cart_vx=float(v[i,0,0]),
                 pole_deg=float(angle[i]), pole_rad_s=float(v[i,1,2]),
                 tip_x=float(tip[i,0]), tip_y=float(tip[i,1]),
                 tip_goal_gap=float(goal_gap[i]), tip_floor_gap=float(floor_gap[i]))
            for i in range(1,len(q))]
    metrics = dict(event=ref["event"], score=ref["score"], decisions=len(u),
                   squared_effort=float((u**2).sum()), saturated=int((abs(u)==1).sum()),
                   sign_changes=(np.where(u[1:]*u[:-1]<0)[0]+2).tolist(),
                   no_contact=intervals(~contact), first_45_deg=first(abs(angle[1:])>=45),
                   max_abs_pole_deg=float(abs(angle).max()), closest_goal_gap=float(goal_gap.min()),
                   leftmost_cart_x=float(q[:,0,0].min()), leftmost_decision=int(q[:,0,0].argmin()),
                   final=data[-1])
    return metrics, data


def differences(a, b, radius):
    n = min(len(a["u"]),len(b["u"]))
    x, y = a["u"][:n], b["u"][:n]
    d = first(x != y)
    check(d is not None, "identical motor sequence")
    qa, qb = [t["q"][:n+1].reshape(n+1,5,3) for t in (a,b)]
    np.testing.assert_array_equal(qa[0],qb[0])
    np.testing.assert_array_equal(a["observations"][0], b["observations"][0])
    return dict(common_decisions=n, first_active_difference=d, commands_at_difference=[x[d-1],y[d-1]],
                first_opposite_sign=first(x*y<0), max_command_gap=float(abs(x-y).max()),
                first_contact_disagreement=first((a["contacts"][:n]>0)!=(b["contacts"][:n]>0)),
                first_different_observation=first((a["observations"][:n]!=b["observations"][:n]).any(1)),
                first_cart_x_difference=first(qa[1:,0,0]!=qb[1:,0,0]),
                first_pose_difference=first((qa[1:]!=qb[1:]).any((1,2))),
                first_tip_gap_of_one_radius=first(np.linalg.norm(
                    qa[1:,-1,:2]-qb[1:,-1,:2],axis=1) >= radius))


def audit():
    g = geometry()
    tapes, rows, details = {}, [], []
    for u, pair, c in archives(g):
        tapes[u] = pair
        row = dict(update=u, hashes=dict(actor=c["actor"],feedback=c["engine"]["trace"],
                   original=c["original"]["trajectory"],motion=c["motion_sha256"]),
                   engine_vs_original=differences(*pair, g["tip_radius"]))
        for j,sim in enumerate(SIMS):
            row[sim], data = episode(pair[j], g, c[sim])
            details.extend(dict(update=u,sim=sim,**d) for d in data)
            if u != UPDATES[0]:
                row[sim]["vs1220"] = differences(tapes[UPDATES[0]][j], pair[j], g["tip_radius"])
        rows.append(row)
    # Validate the qualitative claims against the unrounded first-episode data.
    for i in range(2):
        win, loss, final = (tapes[u][i] for u in UPDATES)
        np.testing.assert_array_equal(win["u"][:2], [-1, -1])
        np.testing.assert_array_equal(final["u"][:2], [1, 1])
        np.testing.assert_array_equal(win["observations"][:3], loss["observations"][:3])
        check(win["u"][2] < loss["u"][2] and
              rows[1][SIMS[i]]["vs1220"]["first_active_difference"] == 3,
              "first motor change")
        check([row[SIMS[i]]["event"] for row in rows] == ["goal","hazard","hazard"],
              "unexpected outcome")
    win, loss, final = (tapes[u][1] for u in UPDATES)
    np.testing.assert_array_equal(np.sign(win["u"][:32]), np.sign(loss["u"]))
    np.testing.assert_array_equal(win["contacts"][:32], loss["contacts"])
    check((loss["u"][6:16] == 1).all() and (loss["u"][16:] == -1).all()
          and (np.diff(win["u"][6:17]) < 0).all(), "Jax2D command timeline")
    check([r["engine_vs_original"]["first_opposite_sign"] for r in rows] == [15,5,3]
          and [r["engine_vs_original"]["first_contact_disagreement"] for r in rows] == [None,6,6],
          "controller and contact ordering")
    return dict(job=JOB, layout=g, checkpoints=rows), details


def figure(g, rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1230 674" role="img" '
           'aria-labelledby="title desc"><title id="title">Cartpole feedback on the authored start</title>'
           '<desc id="desc">Two closed-loop replays reach the same overhead goal at update 1220. '
           'The tip falls to the floor on the right at 2440 and on the left at 24414.</desc>'
           '<rect width="1230" height="674" fill="#faf9f5"/>'
           '<g font-family="Arial,sans-serif" fill="#142f42">']
    add = svg.append
    colors = ["#166692", "#b34516"]

    def label(x, y, text, size=15, weight=400):
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{text}</text>')

    def line(x, y, X, Y, color="#c9d2cf", w=1, dash="none"):
        add(f'<line x1="{x}" x2="{X}" y1="{y}" y2="{Y}" stroke="{color}" '
            f'stroke-width="{w}" stroke-dasharray="{dash}"/>')

    def path(points, j):
        data = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
        dash = "5 3" if j else "none"
        add(f'<polyline points="{data}" stroke="{colors[j]}" stroke-width="2.4" '
            f'fill="none" stroke-linejoin="round" stroke-dasharray="{dash}"/>')

    label(24, 36, "Cartpole   /   Pole-tip paths and wheel commands", 23, 700)
    line(722,29,767,29,colors[0],3)
    label(777,35,"NablaEngine",17)
    line(944,29,989,29,colors[1],3,"5 3")
    label(999,35,"Original Jax2D",17)
    label(24,64,"The colored circles show the full tip radius at the final pose. The small dots mark every fifth decision.")
    for col, u in enumerate(UPDATES):
        x = 34 + 405*col
        # Equal scene scale on both axes. The authored arena runs from x=0 to 5.
        s = 72
        y = 293
        label(x,98,f"Update {u:,}",18,700)
        lo, hi = g["goal_box"]
        add(f'<rect x="{x+s*lo[0]}" y="{y-s*hi[1]}" width="{s*(hi[0]-lo[0])}" '
            f'height="{s*(hi[1]-lo[1])}" fill="#247749"/>')
        label(x+316,138,"Goal",14)
        line(x,y-s*g["floor_y"],x+360,y-s*g["floor_y"],"#932e48",4)
        label(x,288,"Hazard floor",14)
        label(x,319,"Wheel command",15,700)
        label(x,475,"Pole angle from upright",15,700)
        for off in (378,532):
            for tick in (0,15,30,45,60,75):
                line(x+4.8*tick,off-42,x+4.8*tick,off+42,"#dde1dd")
            for dy in (-42,0,42):
                line(x,off+dy,x+360,off+dy)
        for off, text in [(340,"+1"),(425,"−1"),(495,"90°"),(579,"−90°")]:
            label(x-29,off,text,12)
        for j, sim in enumerate(SIMS):
            d = [r for r in rows if r["update"] == u and r["sim"] == sim]
            q = [(x+s*r["tip_x"], y-s*r["tip_y"]) for r in d]
            path(q,j)
            for X,Y in q[4::5]:
                add(f'<circle cx="{X:.2f}" cy="{Y:.2f}" r="3" fill="{colors[j]}"/>')
            X,Y = q[-1]
            add(f'<circle cx="{X:.2f}" cy="{Y:.2f}" r="{s*g["tip_radius"]}" fill="none" '
                f'stroke="{colors[j]}" stroke-width="2"/>')
            path([(x+4.8*(i+k),378-42*r["command"]) for i,r in enumerate(d) for k in [0,1]], j)
            path([(x,532)]+[(x+4.8*r["decision"],532-42*r["pole_deg"]/90) for r in d], j)
            for i,r in enumerate(d):
                if not r["contact"]:
                    line(x+4.8*i,433+7*j,x+4.8*(i+1),433+7*j,colors[j],4)
        for tick in (0,15,30,45,60,75):
            label(x+4.8*tick-5,598,str(tick),13)
        label(x+145,619,"Decision",14)
    label(24,654,"Marks below the wheel commands show decisions without recorded contact. Positive angles lean left. Each trace ends at its own terminal event.",14)
    return "\n".join(svg+["</g></svg>", ""])


def output():
    result, details = audit()
    f = io.StringIO()
    csvfile = csv.DictWriter(f, fieldnames=list(details[0]), lineterminator="\n")
    csvfile.writeheader()
    csvfile.writerows(details)
    return {"motion.csv":f.getvalue(), "motion.svg":figure(result["layout"], details),
            "audit.json":json.dumps(result, indent=2, allow_nan=False)+"\n"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in output().items():
        if args.check:
            check((HERE/name).read_text()==content, f"changed data in {name}")
        else:
            (HERE/name).write_text(content)
        print(name, "verified" if args.check else "written")
