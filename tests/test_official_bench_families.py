"""Regression checks for the additional public locomotion tasks. CPU, no simulator installs."""

import importlib.resources
import math
from unittest.mock import patch

import pytest

from reference.official_bench_families import OUT, score_verified
from scripts import official_nabla as bench


@pytest.mark.parametrize("name", bench.FAMILY_TASKS)
def test_release_override_and_original_interface(name, tmp_path):
    from nablapo.config import resolve

    cfg, protocol = bench.recipe(name)
    base, default_protocol = bench.recipe("cheetah-run")
    assert cfg.values == {**base.values, "task.env": name}
    assert protocol == default_protocol
    assert bench.argv(name, tmp_path)[-2:] == ["--set", f"task.env={name}"]
    recipe = OUT / f"{name}.resolved.toml"
    assert resolve(recipe).values == cfg.values
    audit = bench.read(OUT / "cpu.json")
    info = audit["tasks"][name]
    assert info["recipe_sha256"] == bench.digest(recipe)
    assert info["engine"] == "forest"
    assert info["control"]["dt"] == pytest.approx(
        info["timestep"] * info["substeps"] * info["refine"]
    )
    probe = bench.read(OUT / f"{name}.probe.json")
    assert probe["task"] == name and probe["env"] == name.removeprefix("brax-")
    assert probe["interface_sha256"] == bench.digest(OUT / "cpu.json")
    assert probe["evaluator_sha256"] == bench.digest(bench.ROOT / bench.DMC)
    assert probe["seed"] == bench.SEED
    assert probe["episodes"] == len(probe["fixture_returns"]) == 10
    assert all(map(math.isfinite, probe["fixture_returns"]))
    assert 10 <= probe["decisions"] <= 10 * info["control"]["episode_steps"]
    if name not in bench.BRAX_ASSETS:
        assert probe["decisions"] == 10_000 and probe["evaluator"] == "run_dmc"
    else:
        assert probe["evaluator"] == "run_brax"
        assert info["xml_sha256"] == bench.BRAX_SHA[bench.BRAX_ASSETS[name]]
    with (
        patch("importlib.metadata.version", side_effect=probe["versions"].__getitem__),
        patch.object(importlib.resources, "files", return_value=OUT / "assets/brax"),
    ):
        scorer, native, versions = bench.original_scorer(name)
    assert (scorer.__name__, native, versions) == (
        probe["evaluator"],
        probe["env"],
        probe["versions"],
    )


@pytest.mark.parametrize("name", bench.BRAX_ASSETS)
def test_unchanged_resources_and_changed_asset_rejection(name, monkeypatch, tmp_path):
    import sys

    monkeypatch.syspath_prepend(str((OUT / "assets").resolve()))
    monkeypatch.delitem(sys.modules, "brax", raising=False)
    bench.verify_brax_asset(name)
    path = tmp_path / "envs/assets" / bench.BRAX_ASSETS[name]
    path.parent.mkdir(parents=True)
    path.write_text("<mujoco/>")
    with (
        patch.object(importlib.resources, "files", return_value=tmp_path),
        pytest.raises(ValueError, match="wrong Brax XML"),
    ):
        bench.verify_brax_asset(name)


def test_version_and_provenance_guards(tmp_path):
    with (
        patch("importlib.metadata.version", return_value="0"),
        pytest.raises(ValueError, match="simulator versions"),
    ):
        bench.original_scorer("brax-hopper")
    with pytest.raises(ValueError, match="unknown bench task"):
        bench.original_scorer("halfcheetah")
    (tmp_path / "verified.json").write_text('{"task":"brax-hopper", "actor_sha256":"a"}')
    with (
        patch.object(
            bench, "score_original", return_value={"provenance": {"checkpoint_sha256": "b"}}
        ),
        pytest.raises(ValueError, match="wrong final checkpoint"),
    ):
        score_verified(tmp_path)
    assert not (tmp_path / "original.json").exists()


@pytest.mark.parametrize("name", bench.FAMILY_TASKS)
def test_offline_worker_uses_only_required_xml(name, tmp_path, monkeypatch):
    """A stub ELF header exercises packaging and dispatch only, with no device calls."""
    import sys

    from playgrad.files import write
    from scripts.bench_plan import package
    from scripts.bench_worker import checked_command

    key = "1" * 20
    library = tmp_path / f"libdk_g1_sm_89_{key}.so"
    library.write_bytes(b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00")
    write(tmp_path / (name + ".json"), {"name": name, "library": library.name, "key": key})
    plan = package(name, tmp_path, tmp_path, gpu="L40S")
    bundle = tmp_path / "bundle"
    assets = {p for p in plan["files"] if p.startswith("brax/")}
    if name in bench.BRAX_ASSETS:
        assert assets == {"brax/LICENSE", "brax/envs/assets/" + bench.BRAX_ASSETS[name]}
    else:
        assert not assets
    monkeypatch.setenv("PLAYGRAD_CHECK", "bench-official")
    monkeypatch.chdir(bundle)
    monkeypatch.syspath_prepend(str(bundle))
    monkeypatch.delitem(sys.modules, "brax", raising=False)
    assert checked_command(bench.ROOT, tmp_path)[-2:] == ["--set", f"task.env={name}"]


@pytest.mark.parametrize("name", bench.BRAX_ASSETS)
def test_brax_trainer_enters_stock_loop_with_unused_bound(name, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nablapo.core.trainer import Trainer
    from nablapo.tasks.bench.task import BenchTask
    from scripts import brax_train

    built = SimpleNamespace(space=SimpleNamespace(kind="env"), env=SimpleNamespace(max_reward=None))
    with pytest.raises(ValueError, match="bound in use"):
        brax_train.adapt(built, True)
    built.space.kind = "bins"
    with pytest.raises(ValueError, match="bound in use"):
        brax_train.adapt(built, False)
    built.space.kind = "env"
    log = []
    def check(self):
        cfg = self.cfg.learner
        out = self.task.build({"batch_sizes":(cfg.num_envs,)})
        assert out is built and not cfg.critic.value_bound and built.space.kind == "env"
        assert out.env.max_reward == 1.0
        log.append(out.env.max_reward * (1-cfg.gamma**cfg.window.max_episode_steps)/(1-cfg.gamma))
    monkeypatch.setattr(Trainer, "run", check)
    monkeypatch.setattr(BenchTask, "build", lambda self, ctx: built)
    assert brax_train.main(bench.argv(name, tmp_path)[3:]) == 0
    assert len(log) == 1 and math.isfinite(log[0])
    assert Trainer.run is check
    with pytest.raises(ValueError, match="unexpected engine"):
        brax_train.adapt(built, False)
