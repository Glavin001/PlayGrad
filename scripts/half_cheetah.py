"""Reproduce the full engine's two floor/foot CCD queries on a CPU. No training or CUDA."""

import argparse
import ctypes
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts.official_nabla import require

TASK = "l/mjc_half_cheetah"
PAIR_IDS = (15, 30)
FD = Path("reports/modal/kinetix-check-fd/levels") / TASK
DEVICE = Path("reports/modal/kinetix-check-01/levels") / TASK
DEST = Path("reports/half-cheetah")


class Trace(ctypes.Structure):
    _fields_ = [
        (field, ctypes.c_float)
        for field in (
            "gjk_dim",
            "gjk_distance",
            "needs_epa",
            "status",
            "face",
            "distance",
            "sat",
            "iteration",
            "attach_zero",
            "normal_squared",
        )
    ] + [("triangle", ctypes.c_float * 9)]


PREAMBLE = r"""
#include <algorithm>
#include <cmath>
#include <cfloat>
using std::min;
using std::max;
#define __device__
#define __forceinline__ inline
#define __noinline__
#define __fadd_rn(a,b) ((a)+(b))
#define __fsub_rn(a,b) ((a)-(b))
#define __fmul_rn(a,b) ((a)*(b))
#define __fdiv_rn(a,b) ((a)/(b))
#define __fsqrt_rn sqrtf
struct Trace {
  float gjk_dim,gjk_distance,needs_epa,status,face,distance,sat,iteration,attach_zero,normal_squared;
  float triangle[9];
};
static thread_local Trace* metrics;
"""
TAIL = r"""
extern "C" int detect(const float* input,Trace* trace) {
  metrics=trace;
  auto box=[](const float* p){
    RF P[3],Q[9],S[3];
    cyc_geom<RF>(3,p,p+3,p+12,P,Q,S);
    return cyc_cgeom<cycr::CGeom,RF>(3,0,P,Q,S);
  };
  cycr::Sink sink;
  RF p[30],cd[8],cp[8][3],cn[3];
  for(int i=0;i<30;i++) p[i]=RF(input[i]);
  const int n=bb_box_box_t<RF>(p,p+3,input+12,p+15,p+18,input+27,0.f,cd,cp,cn);
  for(int i=0;i<n;i++) if(cd[i].v < 0.f) metrics->sat++;
  cycr::cy_pair(box(input),box(input+15),sink,nullptr,false);
  return sink.unsupported ? -1 : sink.n;
}
"""


def generated(level):
    from playgrad.families import model_info_with_plan

    info, plan = model_info_with_plan(level)
    unit = plan["units"][plan["forward_unit"] + ".cu"]
    require(
        "#define BOX_BOX_CCD 1" in unit and info["target"]["engine"] == "1.1.0",
        "unexpected stock dispatch",
    )
    return info, unit


def host_detector(m, unit, *, instrumented=True):
    """Host harness for the generated RF contact function, without integration or a solver."""
    from nablaengine import boxbox, dual
    from nablaengine.forest_engine import model_hooks
    from nablaengine.g1_engine import cylccd as cy

    header = model_hooks.convex_mj_header(m)
    require("#define BOX_BOX_CCD 1" in unit, "native CCD expected")
    end = "}  // namespace cycr"
    code = unit[unit.index("namespace cycr {") : unit.index(end) + len(end)]
    for needle, instrument in [
        (
            "if (r.dist > tol || r.dim < 2 || r.separated)",
            "metrics->gjk_dim=r.dim; metrics->gjk_distance=r.dist.v;",
        ),
        (
            "if (!(dist < 0.f)) return;",
            "metrics->needs_epa=needs_epa; metrics->status=pt.status; metrics->face=midx; metrics->distance=dist.v;",
        ),
        (
            "if (lower2 > upper2 || idx < 0) { idx = pidx; break; }",
            "metrics->iteration=it;",
        ),
        ("if (d2 == 0.f) { idx = -1; break; }", "if(d2==0.f) metrics->attach_zero=1;"),
        (
            "if (proj_origin_plane(p3, p2, p1, &r)) return 0.f;",
            """
          metrics->normal_squared=dt3(cr3(p1-p2,p2-p3),cr3(p1-p2,p2-p3)).v;
          float *v=metrics->triangle;
          v[0]=p1.x.v; v[1]=p1.y.v; v[2]=p1.z.v;
          v[3]=p2.x.v; v[4]=p2.y.v; v[5]=p2.z.v;
          v[6]=p3.x.v; v[7]=p3.y.v; v[8]=p3.z.v;
        """,
        ),
    ]:
        require(code.count(needle) == 1, needle)
        if instrumented:
            code = code.replace(needle, instrument + "\n  " + needle)
    helpers = cy.GLOBAL.split("@CSINK@")[1].split("// the forward's contacts")[0]
    source = f"{PREAMBLE}\n{header}\n{dual.RF_DEVICE}\n{cy.CYREC}\n{code}\n{helpers}\n{boxbox.DEVICE}\n{TAIL}"
    with TemporaryDirectory() as folder:
        path = Path(folder) / "pair.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "-x",
                "c++",
                "-",
                "-o",
                str(path),
            ],
            check=True,
            input=source,
            text=True,
        )
        fun = ctypes.CDLL(str(path)).detect
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        fun.argtypes = [ptr, ctypes.POINTER(Trace)]
        fun.restype = ctypes.c_int

    def detect(boxes):
        x = np.ascontiguousarray(boxes, np.float32)
        require(x.shape == (2, 15), "wrong shapes")
        metrics = Trace()
        count = fun(x, ctypes.byref(metrics))
        require(count >= 0, "unsupported query")
        return count, metrics

    return detect


def boxes(m, d, pair):
    ids = [m.pair_geom1[pair], m.pair_geom2[pair]]
    return np.column_stack([d.geom_xpos[ids], d.geom_xmat[ids], m.geom_size[ids]]).astype(
        np.float32
    )


def as_text(vec):
    return " ".join(str(float(v)) for v in vec)


def extract(m, d, pair, angle):
    """Two boxes only, world-fixed box followed by a free box. No controller, joint load or stepping."""
    a, b = m.pair_geom1[pair], m.pair_geom2[pair]
    return f"""<mujoco model="floor_foot">
  <compiler angle="radian"/>
  <worldbody>
    <geom name="floor" type="box" size="{as_text(m.geom_size[a])}" pos="{as_text(d.geom_xpos[a])}"/>
    <body pos="{as_text(d.geom_xpos[b])}" euler="0 0 {float(angle)}">
      <freejoint/>
      <geom name="foot" type="box" size="{as_text(m.geom_size[b])}"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="foot"/>
  </contact>
</mujoco>
"""


def query(m, d, pair, detector):
    x = boxes(m, d, pair)
    count, h = detector(x)
    ids = [m.pair_geom1[pair], m.pair_geom2[pair]]
    distances = [c.dist for c in d.contact if list(c.geom) == ids and c.dist <= 0]
    return (len(distances), count, int(h.sat)), h


def reproduce(xml, detector):
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    (stock, count, sat), h = query(m, d, 0, detector)
    # A one-ulp horizontal sweep leaves the depth of plane penetration unchanged.
    probes = {}
    for offset in range(-4, 5):
        d.qpos[0] = np.float32(m.qpos0[0]) + offset * np.spacing(np.float32(m.qpos0[0]))
        mj.mj_forward(m, d)
        probes[str(offset)] = list(query(m, d, 0, detector)[0])
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    return {
        "boxes": boxes(m, d, 0).tolist(),
        "mujoco": stock,
        "mujoco_distances": d.contact.dist.tolist(),
        "native_ccd": count,
        "primitive": sat,
        "gjk_dim": int(h.gjk_dim),
        "gjk_distance": h.gjk_distance,
        "needs_epa": bool(h.needs_epa),
        "epa_iteration": int(h.iteration),
        "epa_face": int(h.face),
        "distance": h.distance,
        "attach_zero": bool(h.attach_zero),
        "normal_squared": h.normal_squared,
        "triangle": np.asarray(h.triangle).reshape(3, 3).tolist(),
        "sweep_order": ["mujoco", "native_ccd", "primitive"],
        "horizontal_offsets_f32_ulp": probes,
    }


def standalone(xml):
    """Regenerate the contact kernel for the minimal model, independent of the archived run."""
    from nablaengine import jax_ffi
    from nablaengine.model.capability import check_forest

    m = mj.MjModel.from_xml_string(xml)
    require(check_forest(m, foot_pairs=[]).ok(), "unsupported two-box model")
    plan = jax_ffi.build_plan(m, [], "sm_89")
    unit = plan["units"][plan["forward_unit"] + ".cu"]
    return reproduce(xml, host_detector(m, unit))


def same_pose(level, detector):
    ref = DEVICE / "decisions.npz"
    require(
        sha(ref)
        == read(DEVICE.parents[2] / "receipt.json")["hashes"][f"levels/{TASK}/decisions.npz"],
        "changed decisions",
    )
    m = level.model
    d = mj.MjData(m)
    with np.load(ref) as archive:
        z = dict(archive)
    totals = Counter()
    groups = {str(p): Counter() for p in PAIR_IDS}
    sample = None
    xml = None
    for i, before in enumerate(z["before"]):
        for t, pose in enumerate([before, z["poses"][i, 0]]):
            d.qpos[:] = pose[list(level.slots), :3].flatten()
            mj.mj_forward(m, d)
            for p in PAIR_IDS:
                foot = level.shape_ids[m.pair_geom2[p]]
                gpu = bool(z["active_pairs"][i, t, 0, foot])
                (stock, rf, sat), h = query(m, d, p, detector)
                degenerate = bool(h.attach_zero and h.normal_squared == 0 and h.face == -1)
                missing = bool(stock and not gpu)
                stats = {
                    "queries": 1,
                    "mujoco_hit": int(bool(stock)),
                    "gpu_hit": int(gpu),
                    "gpu_miss": int(missing),
                    "gpu_extra": int(gpu and not stock),
                    "rf_miss": int(stock and not rf),
                    "rf_extra": int(rf and not stock),
                    "rf_degenerate_drop": int(degenerate and not rf),
                    "gpu_miss_and_rf_miss": int(missing and not rf),
                    "gpu_miss_and_rf_status6_drop": int(missing and not rf and h.status == 6),
                    "gpu_miss_and_rf_degenerate_drop": int(missing and not rf and degenerate),
                    "gpu_rf_presence_disagree": int(gpu != bool(rf)),
                    "primitive_presence_disagree": int(bool(stock) != bool(sat)),
                    "primitive_multiplicity_disagree": int(stock != sat),
                }
                totals.update(stats)
                groups[str(p)].update(stats)
                if sample is None and missing and not rf and degenerate:
                    xml = extract(m, d, p, pose[foot, 2])
                    minimal = reproduce(xml, detector)
                    np.testing.assert_array_equal(minimal["boxes"], boxes(m, d, p))
                    require(
                        (minimal["mujoco"], minimal["native_ccd"], minimal["primitive"])
                        == (stock, rf, sat),
                        "reduced case diverged",
                    )
                    sample = dict(
                        row=i,
                        substep=t,
                        pair=p,
                        foot=foot,
                        action=z["action"][i].tolist(),
                        gpu_present=gpu,
                        **minimal,
                    )
    require(sample is not None, "no reproducible missing contact")
    return {
        "decisions_sha256": sha(ref),
        "totals": totals,
        "by_pair": groups,
        "example": sample,
    }, xml


def frequencies(x):
    return {
        str(p): dict(sorted(Counter(map(int, x[:, k])).items())) for k, p in enumerate(PAIR_IDS)
    }


def reset_probes(level, detector):
    ref = FD / "references.npz"
    meta = read(FD / "windows.json")
    require(sha(ref) == meta["arrays_sha256"], "changed FD traces")
    with np.load(ref) as z:
        command = z["command"][0]
        direction = z["direction"][0]
        signature = z["signature"][0, :, 1:].reshape(len(command), 2, -1)
        changed = z["switch_1"]
    require(
        (signature[:, 0, :] == -1).all() and np.isin(signature, [-1, *PAIR_IDS]).all(),
        "unexpected reset contacts",
    )
    gpu = np.stack([(signature[:, 1, :] == p).sum(1) for p in PAIR_IDS], axis=1)
    m = level.model
    d = mj.MjData(m)
    reset = level.reset()
    counts = Counter()

    def measure(commands):
        result = []
        for action in commands:
            mj.mj_resetData(m, d)
            d.qpos[:] = reset["q"]
            d.qvel[:] = reset["v"]
            d.ctrl[:] = level.controls(d.qpos, d.qvel, action.astype(float))
            mj.mj_step(m, d)
            require(d.ncon == 0, "first substep has contacts")
            d.qpos[:], d.qvel[:] = level.clip(d.qpos, d.qvel)
            mj.mj_forward(m, d)
            require(
                set(d.contact.geom[:, 1]).issubset(m.pair_geom2[list(PAIR_IDS)]), "unexpected shape"
            )
            row = []
            for pair in PAIR_IDS:
                values, h = query(m, d, pair, detector)
                row.append(values)
                if pair == 15:
                    counts["pair15_no_contact"] += int(values[1] == 0)
                    counts["pair15_zeros_from_degenerate_epa"] += int(
                        values[1] == 0 and h.attach_zero and h.normal_squared == 0
                    )
                else:
                    cosine = abs(boxes(m, d, pair)[1, 3])
                    counts["pair30_different_from_face_threshold_prediction"] += int(
                        values[1] != (4 if cosine > np.float32(0.99605140) else 2)
                    )
            result.append(row)
        return np.array(result)

    center = measure(command)
    switches = []
    for scale in meta["scales"]:
        plus = measure(command + scale * direction)
        minus = measure(command - scale * direction)
        switches.append((plus != center) | (minus != center))
    changes = np.asarray(switches)

    def summary(x, sw):
        return {
            "center_counts": frequencies(x),
            "switches_by_scale": sw.sum(1).tolist(),
            "switches_any": int(sw.any(0).sum()),
        }

    return dict(
        references_sha256=sha(ref),
        samples=len(command),
        scales=meta["scales"],
        gpu_signature=summary(gpu, changed),
        cpu_checks_per_pair=int(len(command) * (1 + 2 * len(switches))),
        cpu_diagnosis=counts,
        **{
            name: summary(center[:, :, j], changes[:, :, :, j].any(-1))
            for j, name in enumerate(["mujoco", "native_ccd", "primitive"])
        },
    )


def audit(dest=DEST):
    level = Level(TASK)
    info, unit = generated(level)
    require(
        info["library_signature"] == read(DEVICE / "family.json")["model"]["library_signature"],
        "audit engine differs",
    )
    traced = host_detector(level.model, unit)
    clean = host_detector(level.model, unit, instrumented=False)

    def detect(boxes):
        count, h = traced(boxes)
        require(count == clean(boxes)[0], "instrumentation changed contact count")
        return count, h

    same, xml = same_pose(level, detect)
    result = {
        "level": TASK,
        "target": info["target"],
        "signature": info["library_signature"],
        "same_pose": same,
        "reset_probes": reset_probes(level, detect),
    }
    write(dest / "audit.json", result)
    (dest / "floor_foot.xml").write_text(xml)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro", action="store_true")
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.repro:
        print(json.dumps(standalone((args.out / "floor_foot.xml").read_text()), indent=2))
    else:
        audit(args.out)
