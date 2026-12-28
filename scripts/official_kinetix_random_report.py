"""Check a completed or partial set of full-size Kinetix random checkpoint panels."""

import math
from pathlib import Path

from playgrad.files import read, sha, write
from scripts.official_kinetix_random import ATTEMPTS, BASE, HASHES, LEVELS, SIZES


def render(root=BASE / "random"):
    preflight = read(BASE / "random_preflight.json")
    records = {(r["agent"], r["size"]): r for r in preflight["profiles"]}
    expected = read(BASE / "evidence.json")["agents"]
    header = """# Frozen checkpoint replay on procedural Kinetix levels

This is an independent evaluation of released weights in original Kinetix and Jax2D. It includes no policy updates or PlayGrad simulator steps. The [release README](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/README.md#L221-L252) specifies 512 levels per size, five attempts per level and the sampler. The [checkpoint metadata](../evidence.json) gives target rates. [JAX abstract evaluation](../random_preflight.json) checked both policies at all three sizes. Tracing alone earns no score.

Each entry follows [the checkpoint example](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/examples/example_pretrained.py#L44-L73) with the corresponding size and checkpoint model settings, including the legacy entity IDs for sfl-paper. We supplied the [procedural evaluation spec](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/experiments/sfl.py#L491-L498) instead of the hand-designed spec. The [sampler](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/kinetix/util/train_utils.py#L59-L70) fixes the level key to 100. The [filter](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/kinetix/environment/ued/distributions.py#L34-L84) simulates 1,024 candidates with 64 idle decisions. It samples without replacement, assigning weight 0.001 to candidates with a first-done-index reward above 0.5 and 1 to others. The [S sampler](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/kinetix/environment/ued/distributions.py#L107-L111) uses a single proposal for adding shapes.

The evaluator retains the example's action-sampling key 1. The cards do not record that key for their procedural results, so the comparison cannot establish identical random streams. [The original evaluator](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/kinetix/util/eval_utils.py#L105-L155) masks after the first episode. Each score pools 2,560 attempts. The distinct at-least-once measure gives credit for any win on a level over five attempts. No result from a smaller panel is substituted.

| Agent | Size | Status | Wins | Score | Card | Gap in pp | Solved ≥1 | Wall | Peak memory |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    rows = []
    for agent in HASHES:
        pooled = []
        for size in SIZES:
            ref = records[agent, size]
            name = agent + "-" + size
            target = ref["card_target"]
            path = root / name / "resources.json"
            result = root / name / "result.json"
            status = "Preflight only"
            w = m = gap = score = once = wins = "—"
            if path.exists():
                info = read(path)
                if (info["agent"], info["size"]) != (agent, size):
                    raise ValueError("Mismatched resource record")
                w = f"[{info['wall_s']} s]({name}/resources.json)"
                m = f"{info['memory_peak_bytes'] / 2**30:.2f} GiB"
                status = f"Exit {info['exit_code']}" if info["exit_code"] != 124 else "Timeout"
                if info["exit_code"] == 0:
                    data = read(result)
                    for k, v in ref.items():
                        if k not in ("output_shapes", "level_tensor_bytes") and data[k] != v:
                            raise ValueError("Inconsistent protocol " + k)
                    a = data["results"]
                    counts = a["wins_by_level"]
                    if (
                        len(counts) != LEVELS
                        or any(type(k) != int or not 0 <= k <= ATTEMPTS for k in counts)
                        or sum(counts) != a["wins"]
                        or a["solve_rate"] != sum(counts) / (LEVELS * ATTEMPTS)
                        or a["fraction_solved_at_least_once"] != sum(k > 0 for k in counts) / LEVELS
                        or not math.isclose(data["delta_from_card"], a["solve_rate"] - target)
                    ):
                        raise ValueError("Incorrect score")
                    wins = sum(counts)
                    pooled.append(wins)
                    score = f"{a['solve_rate']:.3%}"
                    once = f"{a['fraction_solved_at_least_once']:.2%}"
                    gap = f"{data['delta_from_card'] * 100:+.3f}"
                    status = f"[Scored]({name}/result.json)"
            rows.append(
                f"| {agent} | {size.upper()} | {status} | {wins} | {score} | {target:.1%} | {gap} | {once} | {w} | {m} |"
            )
        if len(pooled) == len(SIZES):
            target = expected[agent]["targets"]["random"]["all"]
            rate = sum(pooled) / (LEVELS * ATTEMPTS * len(SIZES))
            rows.append(
                f"| {agent} | All | 7,680 attempts | {sum(pooled)} | {rate:.3%} | {target:.1%} | {(rate - target) * 100:+.3f} | — | — | — |"
            )
    script = Path("scripts/official_kinetix_score.sh")
    return (
        header
        + "\n".join(rows)
        + f"""

Wall time includes setup, compilation and sample generation. Memory is the peak of the container cgroup. Each CPU run has a 540-second timeout. Each full panel requests 655,360 evaluator decisions plus 65,536 filtering decisions. These counts include padded transitions. The earlier [hand-designed scores](../README.md) have different tasks and attempt counts. [Digests](digests.json) bind the complete per-level measurements and resource logs.

## Reproduce

Use the original cached checkpoint files and the prepared isolated environment. The [runner](../../../../scripts/official_kinetix_score.sh) SHA-256 is `{sha(script)}`. The result folder must be new. For example, run the following in the checkout.

```sh
docker compose -f compose.yaml -f scripts/paper.compose.yaml -f scripts/player_matrix.compose.yaml run -T --rm -e PYTHONPATH=/work:/work/upstream/Kinetix dev taskset -c 2,3 .venv-kinetix/bin/python scripts/official_kinetix_random.py preflight
docker compose -f compose.yaml -f scripts/paper.compose.yaml -f scripts/player_matrix.compose.yaml run -T --rm dev taskset -c 2,3 bash scripts/official_kinetix_score.sh sfl-paper s runs/random-sfl-paper-s
```

The S and M panels use two CPU cores and 4 GiB. For L replace `scripts/player_matrix.compose.yaml` with `scripts/official_kinetix_large.compose.yaml` and `-c 2,3` with `-c 0-3` for four CPU cores and 7 GiB. The checkpoint choices are `sfl-paper` and `sfl-1m-envs`. The size choices are `s`, `m` and `l`. Each job evaluates the full unmodified batch. No GPU, alternate seeds or network access are required.
"""
    )


def digests(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.glob("*/*.json"))}


if __name__ == "__main__":
    folder = BASE / "random"
    folder.mkdir(exist_ok=True)
    (folder / "README.md").write_text(render())
    write(folder / "digests.json", digests(folder))
