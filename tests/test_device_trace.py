import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.engine import Engine, pair_products
from playgrad.physics import Thrust
from playgrad.device_trace import capture, verify


def test_mask_and_substeps(tmp_path):
    level=Thrust()
    sim=object.__new__(Engine)
    sim.scene=level.scene
    sim.level=level
    sim.initial=level.reset()
    sim.info={"com_words":0}
    sim.products=pair_products(level.model,level.scene)
    sim.decode=lambda x:x
    goal=jnp.argmax(sim.products==2)
    hazard=jnp.argmax(sim.products==3)
    def fixture(q,v,warm,ctrl,*args):
        ids=jnp.array([[goal],[hazard],[-1],[-1]])
        return q,v,warm,{"pair":ids,"dist":jnp.full(ids.shape,-.01)}
    sim.integrate=fixture
    result=capture(sim,tmp_path/"traces.npz",3)
    assert result==dict(decisions=8,substeps=16,active_contact_rows=2,wins=1,hazards=1)
    with np.load(tmp_path/"traces.npz",allow_pickle=False) as rows:
        assert rows["poses"].shape[:2]==(8,2) and rows["previous_known"].all()
        np.testing.assert_array_equal(rows["expected_event"],[1,-1,0,0,0,0,0,0])
        ref=dict(done=rows["expected_event"]!=0, success=rows["expected_event"]==1,
                 truncated=np.zeros(8,bool),event=rows["expected_event"],steps=rows["step"]+1,
                 input_contacts_known=rows["previous_known"],reward=rows["expected_reward"],
                 last_distance=rows["expected_last_distance"])
        assert verify(rows,ref,max_timesteps=256)["reward_max_abs"]==0.
        with pytest.raises(AssertionError):
            verify(rows,dict(ref,reward=ref["reward"]+.1),max_timesteps=256)
        with pytest.raises(AssertionError):
            verify(rows,ref,max_timesteps=3)
