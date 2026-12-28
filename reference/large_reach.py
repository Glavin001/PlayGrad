"""Diagnostic on the unedited level. No policy gradients or learner settings."""
from itertools import product
from pathlib import Path
import numpy as np
from playgrad.files import read, sha, write

LEVEL = "l/h16_thruster_goal"
SCENE = Path("upstream/Kinetix/kinetix/levels")/(LEVEL+".json")
DEST = Path("reports/official/cross-level/large/reach.json")


def xy(point):
    return np.array([point["0"],point["1"]], dtype=float)


def envelope(data):
    """Real arithmetic bounds up to the first contact, for this scene only."""
    p, s = data["env_params"], data["env_state"]
    disk, = [v for v in s["circle"] if v["active"]]
    floor, left, right, ceiling, target = [v for v in s["polygon"] if v["active"]]
    active = [t for t in s["thruster"] if t["active"]]
    assert len(active) == 2 and not any(j["active"] for j in s["joint"])
    assert all(t["object_index"] == len(s["polygon"]) for t in active)
    assert disk["role"] == 1 and floor["role"] == 3 and target["role"] == 2
    assert not any([disk["rotation"],disk["angular_velocity"],*xy(disk["velocity"])])
    assert all(not v["inverse_mass"] and not v["rotation"] and not any(xy(v["velocity"]))
               for v in (floor,left,right,ceiling,target))
    def vertices(body):
        return xy(body["position"]) + np.array([xy(v) for v in body["vertices"].values()])
    x,y = xy(disk["position"])
    radius = disk["radius"]
    h = y - vertices(floor)[:,1].max() - radius
    gap = vertices(target)[:,1].min() - radius - y
    dxl = x - radius - vertices(left)[:,0].max()
    dxr = vertices(right)[:,0].min() - radius - x
    assert gap > 0 and vertices(ceiling)[:,1].min() > y + radius
    assert vertices(floor)[:,0].min() <= x - dxl and vertices(floor)[:,0].max() >= x + dxr
    gx, gy = xy(s["gravity"])
    assert gx == 0
    forces = np.array([t["power"] * p["base_thruster_power"] for t in active])
    theta = np.array([t["rotation"] for t in active])
    arms = np.array([xy(t["relative_position"]) for t in active])
    dirs = np.stack([np.cos(theta),np.sin(theta)],axis=1)
    # A common body rotation preserves resultant length and each lever torque.
    corners = np.array(list(product([0,1],repeat=len(active))))
    thrust = forces * disk["inverse_mass"]
    a = np.linalg.norm((corners*thrust)@dirs,axis=1).max()
    alpha = disk["inverse_inertia"] * np.sum(forces * np.abs(
        arms[:,0]*dirs[:,1] - arms[:,1]*dirs[:,0]))
    assert a < -gy
    # Semi-implicit Euler displacement under constant acceleration is a * dt²*n(n+1)/2.
    # Bound rotation first, then bound either projection using the Lipschitz
    # constant of sin and cos. The extra step covers contact detection.
    n = int(np.ceil(np.sqrt(2*h/(-gy-a))/p["dt"])) + 1
    turn = alpha * p["dt"]**2*n*(n+1)/2
    accel = (corners*thrust)@dirs
    excess = turn*thrust.sum()
    down = -gy - accel[:,1].max() - excess
    assert down > 0
    ticks = int(np.ceil((np.sqrt(1+8*h/down/p["dt"]**2)-1)/2))+1
    assert ticks <= n
    factor = p["dt"]**2*ticks*(ticks+1)/2
    west = (excess-accel[:,0].min()) * factor
    east = (excess+accel[:,0].max()) * factor
    assert west < dxl and east < dxr
    return dict(gravity=-gy, max_thrust_acceleration=a, max_rotation_rad=turn,
                min_downward=down, rise_needed=gap, clearance=h, substep_limit=ticks,
                left_margin=dxl-west, right_margin=dxr-east)


def main():
    from jax2d import engine
    from reference.official_bridge_policy import simulation
    from reference.command_ablation import play
    from kinetix.environment.spaces import ContinuousActions
    from kinetix.util.saving import load_from_json_file

    scene = read(SCENE)
    bounds = envelope(scene)
    state, fixed, params = load_from_json_file(LEVEL)
    sim = simulation(LEVEL)
    s = scene["env_state"]
    np.testing.assert_allclose(state.circle.inverse_mass[0],s["circle"][0]["inverse_mass"])
    np.testing.assert_allclose(state.thruster.power,[t["power"] for t in s["thruster"]])
    actions = ContinuousActions(params, fixed)
    noop = np.asarray(actions.noop_action())
    channels = [fixed.num_motor_bindings+t["thruster_binding"] for t in s["thruster"]]
    samples = {}
    for pair in product([0,1],repeat=len(channels)):
        command = noop.copy()
        command[channels] = pair
        outcome, tape = play(sim, noop, channels, lambda _:command)
        assert not outcome["won"] and tape["rewards"][-1] < 0
        assert outcome["steps"]*fixed.frame_skip <= bounds["substep_limit"] + fixed.frame_skip
        samples[str(pair)] = outcome
    write(DEST, dict(level=LEVEL, scene=sha(SCENE), source=sha(__file__),
                     engine=sha(engine.__file__), bounds=bounds, original=samples))


if __name__ == "__main__":
    main()
