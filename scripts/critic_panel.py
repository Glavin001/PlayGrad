"""Summarize paired action perturbations and derivative checks across full h4 snapshots."""

import argparse
import csv
from pathlib import Path

import numpy as np

from playgrad.files import read, sha
from scripts.critic_direction import stability


def row(run, source, out, u):
    trace = source / f"direction_{u:06d}.npz"
    results = out / f"original_{u:06d}.npz"
    window = read(trace.with_suffix(".json"))
    original = read(results.with_suffix(".json"))
    if not (
        sha(trace) == original["directions_sha256"] == window["trace_sha256"]
        and sha(results) == original["rows_sha256"]
        and sha(run / f"ckpt/full_{u:06d}.npz")
        == window["checkpoint_sha256"]
        == original["checkpoint_sha256"]
        and window["update"] == original["update"] == u
    ):
        raise ValueError(f"hash or update mismatch {u}")
    arms = original["arms"]
    with np.load(trace, allow_pickle=False) as z, np.load(results, allow_pickle=False) as native:
        fd, stable, changed = stability(z)
        mask = z["mask"]
        if str(z["method"]) != "cuda_vjp" or "ad" not in z:
            raise ValueError("expected a CUDA adjoint report")
        g = z["ad"]
        clip = z["cot_clipped"]
        rows = np.sum(mask, axis=0) > 0
        row = {
            "update": u,
            "active": int(mask.sum()),
            "saturated": window["saturated"],
            "ends": window["within_window_ends"],
            "contact_switches": int(changed[..., :2].any(axis=(0, 3)).sum()),
            "event_switches": int(changed[..., 2:5].any(axis=(0, 3)).sum()),
            "clamp_switches": int(changed[..., 5].any(axis=0).sum()),
            "mean_thrust": float(np.clip((z["raw"] + 1) * 0.5, 0, 1).mean()),
            "active_windows": int(rows.sum()),
            "sign_reversals": window["critic_reverses_reward"],
            "raw_clipped_sign_changes": window["cot_sign_changes"],
            "critic_reward_cosine": window["cosine_reward_critic"],
            "window_improved": window["window_arms"]["predicted"]["better"],
            "window_change": window["window_arms"]["predicted"]["mean_change"],
            "max_input_error": max(original["max_abs_prestate_error"]),
        }
        for name, v, ref, keep in (
            ("reward", g[0], fd[0], stable[0]),
            ("critic", g[1], fd[1], stable[1]),
            ("full", g[2], fd[2], stable[2]),
            ("clipped", clip, fd[2], stable[2]),
        ):
            usable = mask & keep
            test = usable & (abs(ref) > 0.01)
            row.update(
                {
                    f"{name}_l2": float(np.linalg.norm(v[mask])),
                    f"{name}_stable": int(usable.sum()),
                    f"{name}_passes": int(
                        np.sum(usable & (abs(ref - v) <= 0.001 + 0.05 * abs(ref)))
                    ),
                    f"{name}_sign_tests": int(test.sum()),
                    f"{name}_sign_match": int((test & (v * ref > 0)).sum()),
                }
            )
        for name, a in arms.items():
            row[name + "_event_changes"] = int(
                np.sum(native[name + "_event"] != native["base_event"])
            )
            delta = native[name + "_full_discounted"] - native["base_full_discounted"]
            for age in (0, 8, 16, 22):
                group = z["ages"] == age
                if int(group.sum()) != 8:
                    raise ValueError("Unexpected age panel")
                row[f"{name}_better_age_{age}"] = int(np.sum(delta[group] > 1e-6))
                row[f"{name}_worse_age_{age}"] = int(np.sum(delta[group] < -1e-6))
            row[name + "_wins"] = a["wins"]
            row[name + "_score"] = a["mean_score"]
            row[name + "_discounted"] = a["mean_discounted"]
            row[name + "_vs_base"] = a["vs_base"]["mean"]
        for name, d in original["predicted_vs"].items():
            row["predicted_minus_" + name] = d["full_discounted"]["mean"]
            row["predicted_better_" + name] = d["full_discounted"]["better"]
            row["predicted_worse_" + name] = d["full_discounted"]["worse"]
    return row


def render(rows):
    def total(key):
        return sum(int(r[key]) for r in rows)

    lines = [
        "# Frozen h4 action interventions",
        "",
        (
            "Each checkpoint uses eight generated gaps at ages 0, 8, 16 and 22, with common noise between arms. "
            "The numbers are paired diagnostics across 32 starts per checkpoint. Gaps recur across ages and updates."
        ),
        "",
        "## NablaEngine window",
        "",
        (
            f"Across {total('active'):,} active action entries, the reward derivative matched "
            f"{total('reward_passes'):,} of {total('reward_stable'):,} stable differences, "
            f"the critic derivative matched {total('critic_passes'):,} of {total('critic_stable'):,}, "
            f"and the complete derivative matched {total('full_passes'):,} of {total('full_stable'):,}. "
            f"Only {total('full_sign_tests'):,} stable full-objective differences exceeded the 0.01 "
            "magnitude threshold for sign testing. These comparisons retain the training precision."
        ),
        "",
        (
            "Agreement counts use interior controls through the first episode end, with two adjacent stable "
            "finite-difference scales. The clipped column compares the trainer's modified backward result "
            "with the same unclipped reference. A pair switch means at least one perturbed contact bitset "
            "changed. The critic flip count includes every change in sign from reward alone, including small derivatives."
        ),
        "",
        "| Update | Thrust | Active | Pair switches | Raw passes / stable | Clipped passes / stable | Reward L2 | Critic L2 | Critic flips | Better windows |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {update} | {mean_thrust:.3f} | {active} | {contact_switches} | {full_passes}/{full_stable} | {clipped_passes}/{clipped_stable} | {reward_l2:.4g} | {critic_l2:.4g} | {sign_reversals} | {window_improved}/32 |".format(
                **r
            )
        )
    lines += [
        "",
        "## Complete original Kinetix episodes",
        "",
        (
            f"The proposed offset raised the short objective in {total('window_improved')} of "
            f"{32 * len(rows)} windows. It raised the complete original discounted return in "
            f"{total('predicted_better_base')} cases, lowered it in {total('predicted_worse_base')}, "
            f"and left {32 * len(rows) - total('predicted_better_base') - total('predicted_worse_base')} "
            "within 0.000001 of baseline. The counts describe this panel alone."
        ),
        "",
        (
            "The columns headed Δ show the proposed raw action direction minus each comparison arm in "
            "mean discounted return including the prefix. Each wins column counts hard successes out of 32. "
            "Offsets have L2 norm 0.08 when a usable direction exists. No policy parameter is updated."
        ),
        "",
        "| Update | Base wins | Proposed | Opposite | Random | Clipped | Δ vs base | Δ vs opposite | Δ vs random | Better / worse vs base |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| {update} | {base_wins} | {predicted_wins} | {opposite_wins} | {random_wins} | {cot_clipped_wins} | {predicted_minus_base:+.6f} | {predicted_minus_opposite:+.6f} | {predicted_minus_random:+.6f} | {predicted_better_base} / {predicted_worse_base} |".format(
                **r
            )
        )
    changes = sum(total(k) for k in rows[0] if k.endswith("_event_changes"))
    lines += [
        "",
        "## Intervention timing",
        "",
        (
            f"Across all six intervention arms, {changes} paired episodes changed their hard event or timeout. "
            "Each cell below counts improvements in complete discounted return against the unchanged actor "
            "out of eight starts at each age. The order is 0, 8, 16 and 22 decisions since reset. "
            "A zero includes ties and losses. The [CSV](panel.csv) separates them."
        ),
        "",
        "| Update | Proposed | Opposite | Random | Reward alone | Critic alone | Clipped |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        values = [str(r["update"])]
        for name in ("predicted", "opposite", "random", "reward", "critic", "cot_clipped"):
            values.append(" / ".join(str(r[f"{name}_better_age_{age}"]) for age in (0, 8, 16, 22)))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    log = read(args.run / "gradients.json")
    updates = log.get("direction_updates", log["paired_updates"])
    if len(set(updates)) != len(updates) or not set(updates) <= set(log["paired_updates"]):
        raise ValueError("Every direction update needs a distinct paired checkpoint")
    rows = [row(args.run, args.source, args.out, u) for u in updates]
    with (args.out / "panel.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "panel.md").write_text(render(rows))
