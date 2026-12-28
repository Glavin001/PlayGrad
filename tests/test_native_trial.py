"""Exercise the real three trainers with a shared CPU test double."""
from pathlib import Path
import numpy as np
from nablapo.tasks.api import Built, SamplerSpace
from playgrad.files import read, sha
from playgrad.gpu_task import ThrustTask, ThrustControl, load_variants
from scripts.native_trial import run


class Double:
    backend="test_only"
    scene={"env_params":{"dt":1/60,"max_timesteps":5},"static_env_params":{"frame_skip":2}}

    def step(self,state,ctrl):
        x=-.02*ctrl[:,4]
        return state._replace(q=state.q.at[:,0].add(x),step=state.step+1,reward=x)


def test_uninterrupted_matching(tmp_path,monkeypatch):
    def build(self,ctx):
        env=ThrustControl(Double(),load_variants(Path("fixtures"),sha("fixtures/h4.xml")))
        env.record_decisions=True
        return Built(env,SamplerSpace("env",0),{"physics":{"backend":"test_only"}},tuple(ctx["batch_sizes"]))

    monkeypatch.setattr(ThrustTask,"build",build)
    rows=[]
    for method in ("ppo","nablapo","shac"):
        out=tmp_path/method
        run(method,out,updates=2,n=8,horizon=4,interval=2)
        from scripts.gpu_worker import check_actor, check_ppo
        (check_ppo if method=="ppo" else check_actor)(out,2)
        assert not (out/"resume.json").exists()
        rows.append(read(out/"trial.json"))
        assert rows[-1]["episodes_started"]==16 and rows[-1]["decisions"]==64
        with np.load(out/"ckpt/actor_000000.npz",allow_pickle=False) as f:
            params={k:f[k] for k in f if k.startswith("actor/")}
            assert params
            if method=="ppo":
                reference=params
            else:
                for name in reference:
                    np.testing.assert_array_equal(params[name],reference[name])
    assert rows[0]["first_starts"]==rows[1]["first_starts"]==rows[2]["first_starts"]
    np.testing.assert_allclose([r["first_thrust"] for r in rows],rows[0]["first_thrust"],atol=1e-6)
