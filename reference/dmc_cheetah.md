# Cheetah control in the original DeepMind Control Suite

This replay requires separate control checkpoints after bootstrap.

```sh
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev bash scripts/dmc_cheetah.sh
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev python -m pytest -q tests/test_dmc_cheetah.py
```

This uses two local CPU cores and a 4 GB Docker memory limit. The script
extracts the hashed CPU dependency subset from the training lock into a
temporary Linux virtual environment and removes it after replay. The pinned
dm_control XML emits a MuJoCo deprecation warning about `settotalmass`.
The original model is unchanged.
