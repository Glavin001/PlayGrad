import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.engine import batch_reset
from playgrad.levels import Level
from playgrad.windows import controls,measure,references,run
from scripts.windows import local

CASE=dict(probes=[dict(binding=4,component=0)],probe=[.25,-.35,.45,-.55,.32,.48])


def test_selection_is_independent_of_ad():
    # A discontinuity on the widest bracket forces the narrower pair.
    values=np.array([[.01,.01],[.003,.003],[.001,.001]])
    crossed=np.array([[True,False],[False,True],[False,False]])
    idx,fd=references(np.zeros(2),values,-values,crossed)
    assert idx.tolist()==[1,-1]
    result=measure(idx,fd,np.array([-1.,1.]),crossed)
    assert result["stable"]==1 and result["agreement"]==0 and result["same_sign"]==0
    with pytest.raises(FloatingPointError):
        measure(idx,fd,np.array([np.nan,1.]),crossed)


def test_real_cpu_windows():
    x,d,_,_=controls(CASE,2)
    assert x.shape==d.shape==(16,2,6)
    result=local(Level("s/h4_thrust_aim"),CASE,2)
    assert result["native_score_1"]["4"]["nonzero"]==0
    assert result["selected_velocity_1"]["4"]["significant"]==2


def test_directional_scan_with_terminal_mask():
    # Mechanical test double for indexing, causality and masking only.
    class Fixture:
        level=Level("s/h4_thrust_aim")
        def reset(self,n):
            return batch_reset(self.level.reset(),n)
        def trace_step(self,state,actions):
            v=state.v.at[:,0].add(actions[:,4])
            event=jnp.where(state.step==2,1,0)
            slots=jnp.full((len(actions),2,1),-1,dtype=jnp.int32)
            return state._replace(v=v,step=state.step+1,event=event,score=v[:,0]),(None,None,slots,slots)
    result,arrays=run(Fixture(),CASE,4)
    assert len(result)==8
    assert result["selected_velocity_4"]["by_binding"]["4"]["numeric_gate"]
    assert arrays["selected_velocity_16_ad"]==pytest.approx(arrays["direction"][:3,:,4].sum(0)/4)
    assert all(r["future_max"]==r["disconnected_max"]==0 for r in result.values())
