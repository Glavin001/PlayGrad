"""Reference cases for Kinetix overlaps suppressed by the impulse solver."""
import sys
import jax
import jax.numpy as jnp
from kinetix.util.saving import load_from_json_file
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType,ObservationType

from playgrad.files import write

LEVEL="m/arm_left"


def cases():
    # Only roles, fixed circle centers and collision modes change. The two arm
    # links share a joint. The first link is also pinned to a fixed circle.
    for product in (2,3):
        for name,ids in (("joint_polygons",[4,5]),("pinned",[4,6]),
                         ("fixed_disks",[6,7]),("separated",[7,8])):
            yield dict(name=f"{name}_{product}",roles={str(ids[0]):1,str(ids[1]):product},
                       centers={"7":[2.49,2.64]} if name=="fixed_disks" else {}, modes={})
    yield dict(name="priority",roles={"4":1,"5":2,"6":3},centers={},modes={})
    yield dict(name="disabled",roles={"4":1,"6":2},centers={},modes={"6":0})
    yield dict(name="override",roles={"4":1,"6":2},centers={},modes={"6":0,"4":2})
    yield dict(name="edge",roles={"0":1,"7":3},centers={"7":[2.5,.41]},modes={})


def main(path):
    base,fixed,p=load_from_json_file(LEVEL)
    env=make_kinetix_env(ActionType.CONTINUOUS,ObservationType.SYMBOLIC_FLAT,None,p,fixed,auto_reset=False)
    def scenario(spec):
        roles=jnp.zeros((9,),dtype=base.circle_shape_roles.dtype)
        polygon,circle=base.polygon,base.circle
        for i,role in spec["roles"].items():
            roles=roles.at[int(i)].set(role)
        for i,center in spec["centers"].items():
            circle=circle.replace(position=circle.position.at[int(i)-6].set(jnp.array(center)))
        for i,mode in spec["modes"].items():
            i=int(i)
            if i<6:
                polygon=polygon.replace(collision_mode=polygon.collision_mode.at[i].set(mode))
            else:
                circle=circle.replace(collision_mode=circle.collision_mode.at[i-6].set(mode))
        return base.replace(polygon=polygon,circle=circle,polygon_shape_roles=roles[:6],circle_shape_roles=roles[6:])
    @jax.jit
    def decision(state):
        _,_,reward,done,info=env.step(jax.random.PRNGKey(0),state,jnp.zeros(6),p)
        return reward, done, info["GoalR"]
    rows=[]
    for spec in cases():
        r,d,g=decision(scenario(spec))
        rows.append(dict(**spec,reward=float(r),done=bool(d),goal=bool(g)))
        print(spec["name"],float(r),flush=True)
    write(path,dict(level=LEVEL,rows=rows))


if __name__=="__main__":
    main(sys.argv[1])
