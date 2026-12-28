"""Inject the same substeps into the original Kinetix oracle and the port."""
import numpy as np
import jax.numpy as jnp
from playgrad.files import read, sha
from playgrad.engine import Engine, pair_products, batch_reset
from playgrad.physics import Thrust
from scripts.ppo_audit import audit_loss


def test_original_scoring_on_identical_substeps():
    evidence=read("reports/native-rules.json")
    assert sha("upstream/Kinetix/kinetix/environment/env.py")==evidence["source"]
    sim=Thrust()
    # Use the real Engine.step, replacing just the integrator and contact buffer
    # decoder with the same substep tape used in reference/kinetix_bridge.py.
    engine=object.__new__(Engine)
    engine.level=sim
    engine.scene=sim.scene
    engine.info={"com_words":0}
    engine.products=pair_products(sim.model,sim.scene)
    engine.decode=lambda row: row
    goal,hazard=[int(np.flatnonzero(np.asarray(engine.products)==role)[0]) for role in (2,3)]
    for row in evidence["rows"]:
        state=sim.reset()
        state["step"]=255 if row["deadline"] else 0
        state["distance"]=-1. if row["cold"] else 4.
        it=iter(zip(row["flags"],row["positions"],strict=True))
        def replay(q,v,warm,ctrl,*args):
            flag,positions=next(it)
            xy=jnp.float32([positions[i] for i in sim.slots])
            q=q.reshape(1,-1,3).at[0,:,:2].set(xy).reshape(1,-1)
            table=dict(pair=jnp.array([[goal,hazard]]),dist=jnp.float32(
                [[-1 if flag & 1 else 1,-1 if flag & 2 else 1]]))
            return q,v,warm,table
        engine.integrate=replay
        after=engine.step(batch_reset(state,1),jnp.float32([evidence["action"]]))
        assert bool(after.event[0]==1)==row["success"]
        assert bool(after.event[0]!=0 or after.step[0]>=256)==row["done"]
        np.testing.assert_allclose(after.reward,row["reward"],atol=2e-6)
        np.testing.assert_allclose(after.distance,row["last_distance"],atol=2e-6)
        values=sim.outcome(state["step"]+1,int(after.event[0]),state["distance"],row["distance"])
        np.testing.assert_allclose(values[2:],(row["reward"],row["last_distance"]),atol=2e-6)


def test_ppo_reference_loss():
    assert max(audit_loss().values()) < 1e-4
