import jax
import jax.numpy as jnp
import numpy as np

from playgrad.files import read
from playgrad.levels import Level
from playgrad.physics import load
from playgrad import overlaps,kinetix_tape


def scenario(level, row):
    scene=load(level)
    data=scene["env_state"]
    for b in data["polygon"]+data["circle"]:
        key=str(b["id"])
        b["role"]=row["roles"].get(key,0)
        b["position"]=row["centers"].get(key,b["position"])
        b["collision_mode"]=row["modes"].get(key,b["collision_mode"])
    return Level(level,scene=scene)


def test_hidden_impulse_pairs_against_native_scoring():
    reference=read("reports/overlap-events.json")
    for row in reference["rows"]:
        level=scenario(reference["level"],row)
        initial=level.reset()
        cpu,tape=kinetix_tape.from_cpu(level,initial,[0.]*6)
        assert cpu["event"]==cpu["reward"]==row["reward"],row["name"]
        assert cpu["terminated"]==row["done"] and (cpu["event"]==1)==row["goal"]
        assert not set(map(tuple,cpu["contacts"])) & {(i,j) for i,j,_ in level.score_pairs}
        assert not set(map(tuple,cpu["contacts"])) & {(j,i) for i,j,_ in level.score_pairs}
        # The device path consumes batches on the incoming pose and has a hard event mask.
        q=jnp.broadcast_to(jnp.float32(initial["q"]),(3,len(initial["q"])))
        def events(pose):
            return overlaps.include(level,pose,jnp.zeros(3,jnp.int32),jnp)
        np.testing.assert_array_equal(jax.jit(events)(q),np.full(3,cpu["event"]))
        for i,j,product in level.score_pairs:
            assert tape["active_pairs"][0,0,i,j]==overlaps.touching(level,q[0],i,j)
        assert np.isfinite(cpu["q"]).all()


def test_physical_role_pairs_are_not_duplicated():
    for name in read("locks/inventory.json")["kinetix"]:
        assert not Level(name).score_pairs,name


def test_isolated_rollouts_include_hard_event_with_zero_pose_derivative():
    level=scenario("m/arm_left",read("reports/overlap-events.json")["rows"][0])
    q=jnp.float32(level.reset()["q"])
    def score(p):
        return overlaps.include(level,p,jnp.float32(0.),jnp)
    assert score(q)==1
    np.testing.assert_array_equal(jax.grad(score)(q),jnp.zeros_like(q))
    # Moving body 5 away from its anchor distinguishes overlap from connectivity.
    displaced=q.at[3*level.slots[5]].add(3.)
    assert score(displaced)==0


def test_rerun_hashes_and_native_outcomes():
    from playgrad.files import sha
    replay=read("reports/overlap-replay.json")
    for size,section in replay.items():
        assert sha(f"reports/overlap-baseline/{size}-scores.npz")==section["archive_sha256"]
        assert section["layouts"]*3==len(section["cases"])
        with np.load(f"reports/procedural-sweep/{size}-scores.npz",allow_pickle=False) as tape:
            for row in section["cases"]:
                key=row["index"],("idle","held","alternating").index(row["policy"])
                assert row["after"]==tape["port_events"][key]
                assert row["after_steps"]==tape["port_steps"][key]
                assert row["original"]==tape["heldout_events"][key]
                assert abs(tape["port_rewards"][key].sum()-row["after_score"])<1.e-6
