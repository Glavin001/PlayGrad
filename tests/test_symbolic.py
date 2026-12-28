import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pathlib import Path

from playgrad.files import read,sha
from playgrad.levels import Level
from playgrad.observations import initial_contacts,make_observer,observed_step,observe_state
from scripts.symbolic import compare
from scripts.symbolic_vendor import source


def test_pinned_renderers_and_evidence():
    assert source()==Path("playgrad/_kinetix_features.py").read_text()
    saved=read("reports/symbolic.json")
    assert saved["passed"]==74 and set(saved["levels"])==set(read("locks/inventory.json")["kinetix"])
    assert sha("reports/symbolic-reset.npz")==saved["reference_sha256"]
    assert saved["features_sha256"]==sha("playgrad/_kinetix_features.py")
    assert sum(v["decisions"] for v in saved["device_tape"].values())==1248


@pytest.mark.parametrize("name",["s/h4_thrust_aim","m/arm_left","l/chain_lander"])
def test_symbolic_modes(name):
    with np.load("reports/symbolic-reset.npz",allow_pickle=False) as data:
        assert compare(name,data)["passed"]
    level=Level(name)
    with pytest.raises(ValueError):
        make_observer(level,"blind")
    start=level.reset()
    action=[.3,.25,.15,0,.2,.5]
    nxt,mask=observed_step(level,start,action)
    assert nxt==level.step(start,action)
    actor=make_observer(level)
    obs=observe_state(actor,nxt,mask)
    assert obs.attention_mask.shape==(4,len(level.bodies),len(level.bodies))
    assert not initial_contacts(level).any()


def test_position_gradient():
    sim=Level("s/h4_thrust_aim")
    observe=make_observer(sim)
    s=sim.reset()
    i=list(sim.slots)[0]
    def position(q):
        return observe(q,jnp.float32(s["v"]),initial_contacts(sim)).polygons[i,0]
    actual=jax.grad(position)(jnp.float32(s["q"]))
    np.testing.assert_array_equal(actual,np.eye(len(s["q"]))[0])


def test_observe_export(tmp_path):
    from playgrad.observations import export
    out=tmp_path/"fields.npz"
    export("kinetix/s/h4_thrust_aim","symbolic_entity",out,9)
    with np.load(out,allow_pickle=False) as arrays:
        assert len(arrays.files)==11
        assert arrays["attention_mask"].shape==(4,7,7)
    with pytest.raises(FileExistsError):
        export("kinetix/s/h4_thrust_aim","symbolic_flat",out)
