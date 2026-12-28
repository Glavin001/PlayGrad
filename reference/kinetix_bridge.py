"""Use the pinned KinetixEnv with a supplied substep tape instead of Jax2D.

This is an independent oracle. It runs original action processing, scoring, observation
and timeout code in the Kinetix environment. The only substitution is physics_engine.step.
"""
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
from flax import struct
from kinetix.environment.env_state import EnvState
from kinetix.environment.env import KinetixEnv, make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file
from playgrad.files import sha, write


@struct.dataclass
class Replay(EnvState):
    cursor: int = 0
    poses: object = None
    active_pairs: object = None
    applied: object = None


class ReplayPhysics:
    """Index active-pair matrices using the original three pair tables."""
    def __init__(self, reference, fixed):
        self.n = fixed.num_polygons
        self.poly_poly_pairs = reference.poly_poly_pairs
        self.circle_poly_pairs = reference.circle_poly_pairs
        self.circle_circle_pairs = reference.circle_circle_pairs

    def step(self, state, params, action):
        idx, n = state.cursor, self.n
        mask, poses = state.active_pairs[idx], state.poses[idx]
        def manifold(pairs, a, b):
            return SimpleNamespace(active=mask[pairs[:,0]+a,pairs[:,1]+b])
        contacts = (manifold(self.poly_poly_pairs,0,0), manifold(self.circle_poly_pairs,n,0),
                    manifold(self.circle_circle_pairs,n,n))
        def place(body, p):
            return body.replace(position=p[:,:2], rotation=p[:,2], velocity=p[:,3:5],angular_velocity=p[:,5])
        return state.replace(polygon=place(state.polygon,poses[:n]),circle=place(state.circle,poses[n:]),
                             cursor=idx+1,applied=action), contacts


class Oracle(KinetixEnv):
    def __hash__(self):
        # Upstream hash omits the injected engine, which can incorrectly reuse
        # a trace cached for the original physics implementation.
        return hash((super().__hash__(),id(self.physics_engine)))


def setup(name):
    state, fixed, params = load_from_json_file(name)
    ordinary = make_kinetix_env(ActionType.CONTINUOUS,ObservationType.SYMBOLIC_FLAT,None,
                                 params,fixed,auto_reset=False)
    adapter = ReplayPhysics(ordinary.physics_engine,fixed)
    oracle = Oracle(ordinary.action_type,ordinary.observation_type,fixed,physics_engine=adapter,auto_reset=False)
    assert ordinary != oracle
    def fields(body):
        return jnp.column_stack((body.position,body.rotation,body.velocity,body.angular_velocity))
    poses = jnp.concatenate((fields(state.polygon),fields(state.circle)))
    command = jnp.float32([.1,-.2,.3,-.4,.65,0])
    processed = ordinary.action_type.process_action(command,state,fixed)
    replay=Replay(**vars(state),poses=jnp.stack([poses]*fixed.frame_skip),
                  active_pairs=jnp.zeros((fixed.frame_skip,len(poses),len(poses)),bool),
                  applied=jnp.zeros_like(processed))
    return oracle, replay, params, command


def main():
    oracle,base,params,cmd=setup("s/h4_thrust_aim")
    rows=[]
    for a,b,deadline,cold in [(0,0,False,True),(0,0,False,False),(1,2,False,False),(2,1,False,False),
                              (3,0,False,False),(0,1,False,False),(0,0,True,False),(1,0,True,False)]:
        mask=base.active_pairs
        for i,value in enumerate((a,b)):
            for bit,other in [(1,6),(2,5)]:
                if bit & value:
                    mask=mask.at[i,4,other].set(True).at[i,other,4].set(True)
        state=base.replace(poses=base.poses.at[0,4,0].add(.25),active_pairs=mask,
                           timestep=jnp.int32(params.max_timesteps-1 if deadline else 0),
                           last_distance=jnp.float32(-1. if cold else 4.))
        obs,nxt,reward,done,info=oracle.step(jax.random.PRNGKey(92),state,cmd,params)
        assert int(nxt.cursor)==2
        rows.append(dict(flags=[a,b],deadline=deadline,cold=cold,reward=float(reward),done=bool(done),
                         success=bool(info["GoalR"]),distance=float(info["distance"]),
                         last_distance=float(nxt.last_distance),applied=nxt.applied.tolist(),
                         observation_shape=list(obs.shape),positions=state.poses[:,:,:2].tolist()))
    write("reports/native-rules.json",dict(source=sha(Path("upstream/Kinetix/kinetix/environment/env.py")),
          revision="80ee9c292837c825cafaf9889323fdcc212efd1b",action=cmd.tolist(),rows=rows))
    print([(r["flags"],r["success"],r["reward"]) for r in rows])


if __name__=="__main__":
    main()
