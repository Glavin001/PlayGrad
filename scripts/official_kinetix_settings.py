"""Render the source-linked setting ledger entirely from local pinned evidence."""

import ast
import json
import math
import shlex

from playgrad.files import read
from scripts.official_kinetix import BASE, PINS, ROOTS, recipes


def source(revision, loc, label=None):
    path, line = loc.split(":")
    return f"[{label or loc}](https://github.com/FLAIROx/Kinetix/blob/{PINS[revision]}/{path}#L{line})"


def fmt(value):
    if isinstance(value, list):
        return f"{len(value)} entries"
    return "`" + json.dumps(value, ensure_ascii=False).replace("|", "\\|") + "`"


def render():
    lines = [
        "# Kinetix settings by source line",
        "",
        "The tables show YAML merge order within each key, then the value returned by the original normalizer. Each linked JSON preserves complete lists, generated environment parameters, grouped overrides, loop counts and the exact source revision. A configured field can be unused by a particular loop. See the [execution notes](README.md) for those cases.",
        "",
    ]
    for rev, root in ROOTS.items():
        lines += [
            f"## {rev.title()} profiles",
            "",
            f"[Entry point status and dependency versions]({rev}/index.json) · [Normalisation]({f'https://github.com/FLAIROx/Kinetix/blob/{PINS[rev]}/kinetix/util/config.py'})",
            "",
            "| Profile | Source and arguments | Capacity | Windows | Actions | Training evaluation |",
            "| --- | --- | --- | ---: | ---: | --- |",
        ]
        profiles = {k: read(BASE / rev / (k + ".json")) for k in recipes(rev)}
        for k, p in profiles.items():
            n, e = p["normalized"], p["effective"]
            entry = shlex.join(["experiments/" + p["experiment"] + ".py", *p["argv"]])
            if k == "h4-local":
                entry = "reference/kinetix_ppo.py (see resolved overrides)"
            evaluation = (
                f"{n['num_eval_levels']} × {n['eval_num_attempts']}"
                if e.get("evaluation_enabled")
                else "off"
                if k != "offline-bc"
                else "dataset required"
            )
            lines.append(
                f"| [{k}]({rev}/{k}.json) | `{entry}` | {n['env_size_name']} | {e.get('loop_iterations', '—')} | {e.get('training_decisions', '—')} | {evaluation} |"
            )
        lines += [
            "",
            "Windows count outer iterations for PLR. Training evaluation is the configured count of named levels × attempts. Additional random evaluation work is excluded. The SFL size rows explicitly pair each size with its own evaluation roster.",
            "",
        ]
        for k in ("ppo", "sfl", "plr", "h4-local", "offline-bc"):
            if k not in profiles:
                continue
            p = profiles[k]
            lines += [
                f"### {rev} / {k}",
                "",
                "| Input | Ordered assignments | Normalized |",
                "|---|---|---|",
            ]
            for key, values in p["origins"].items():
                final = key.split(".")[-1]
                field = p["normalized"]
                if key.startswith("eval_env_size."):
                    field = field["eval_env_size"]
                trail = " → ".join(
                    (source(rev, src) if src.startswith("configs/") else src) + " " + fmt(v)
                    for src, v in values
                )
                lines.append(f"| `{key}` | {trail} | {fmt(field[final])} |")
            lines += [""]
        path = "kinetix/environment/ued/ued_state.py"
        node = next(
            k
            for k in ast.parse((root / path).read_text()).body
            if isinstance(k, ast.ClassDef) and k.name == "UEDParams"
        )
        lines += [
            f"### {rev} / procedural generation",
            "",
            "The settings below apply to the random level sampler. List-based training uses the named scenes instead.",
            "",
            "| Setting | Default | S | M | L |",
            "|---|---:|---:|---:|---:|",
        ]
        for f in node.body:
            if not isinstance(f, ast.AnnAssign):
                continue
            key = f.target.id
            value = math.pi if ast.unparse(f.value) == "math.pi" else ast.literal_eval(f.value)
            small = (
                source(
                    rev,
                    "kinetix/util/config.py:61"
                    if rev == "tag"
                    else "kinetix/environment/ued/distributions.py:111",
                    "1",
                )
                if key == "add_shape_n_proposals"
                else fmt(value)
            )
            lines.append(
                f"| {source(rev, path + ':' + str(f.lineno), key)} | {fmt(value)} | {small} | {fmt(value)} | {fmt(value)} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    (BASE / "settings.md").write_text(render())
