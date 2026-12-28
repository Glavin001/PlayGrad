"""Historical release evidence must refer to the historical world files."""
from pathlib import Path
import math
import yaml

from playgrad.files import read, sha


def test_tagged_inventory():
    p = Path("upstream/Kinetix-paper")
    record = read("reports/official/paper-worlds.json")
    assert record["commit"] == Path("locks/kinetix-paper.txt").read_text().split()[1] == "eed109cb40d777f5ca62eddda134d74d92543870"
    assert record["dependencies"]["jax2d"] == "1.0.0"
    assert record["dependencies"]["jax"] == record["dependencies"]["jaxlib"] == "0.4.35"
    assert record["dependencies"]["numpy"] == "1.26.4"
    def cfg(name):
        return yaml.safe_load((p/"configs"/(name+".yaml")).read_text())
    assert record["seed"] == cfg("sfl")["seed"]
    assert record["config"] == cfg("env/entity")
    assert record["official"] == cfg("eval/eval_all")["eval_levels"]
    assert len(set(record["official"])) == 74 and not record["extras"]
    assert set(record["levels"]) == set(record["official"])
    for name, row in record["levels"].items():
        assert row["sha256"] == sha(p/"worlds"/(name+".json"))
        assert math.isfinite(row["reward"]) and row["observation_shapes"] and row["action"]
