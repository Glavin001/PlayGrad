"""Single-variable ablations of the pinned NablaPO learner on Kinetix. EXPERIMENTAL, never the baseline.

The installed library is never modified. Each arm is either one configuration override or a set of
exact text replacements of upstream source, applied in memory to the module before its first import.
A replacement must match exactly once, so upstream drift fails instead of silently changing an arm.

`upstream` has no replacements and no overrides. PROBES only call an observer from the host loop. They
add no operation to any jitted learner program, which `python -m playgrad.stability.run --plain` checks
by training without them.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field

FREEZE = 244  # updates, about 1M transitions. Chosen before any run.

TRAINER, WINDOWS, TARGETS = (f"nablapo.core.{m}" for m in ("trainer", "windows", "targets"))
ACTOR = "nablapo.nets.actor"


@dataclass(frozen=True)
class Arm:
    question: str
    patches: dict = field(default_factory=dict)  # module -> ((old, new), ...)
    overrides: tuple = ()


ARMS = {
    "upstream": Arm("Does the released recipe lose solved policies?"),
    "frozen-norm": Arm(
        f"Does normalization drift after update {FREEZE} contribute?",
        {TRAINER: ((
            "            cnorm, samp = j_stats(cnorm, samp, outs, tgt)\n",
            f"            cnorm, samp = j_stats(cnorm, samp, outs, tgt) if it < {FREEZE} else (cnorm, samp)\n"),)}),
    "sync-ema": Arm(
        "Does averaging the normalizer with the same decay as the weights help the EMA actor?",
        # j_ema already averages obs_norm with the weights. Upstream then overwrites it with the newest statistics.
        {TRAINER: ((
            '                if actor_ema is not None:\n'
            '                    actor_ema = {**actor_ema, "obs_norm": (cnorm[0], cnorm[1])}\n', ""),)}),
    "fp32-critic": Arm(
        "Does tf32 critic arithmetic matter?",
        {TRAINER: (("critic_net.make(L.actor.precision, C.activation, C.norm)",
                    'critic_net.make("fp32", C.activation, C.norm)'),)}),
    "fp32-targets": Arm(
        "Does storing the regression observations in bfloat16 matter?",
        {WINDOWS: (("jax.lax.stop_gradient(hist).astype(jnp.bfloat16)",
                    "jax.lax.stop_gradient(hist).astype(jnp.float32)"),),
         TARGETS: (("hist=jnp.zeros((k, horizon, n, hist_dim), jnp.bfloat16)",
                    "hist=jnp.zeros((k, horizon, n, hist_dim), jnp.float32)"),)}),
    "full-precision": Arm(
        "The general form of fp32-targets, for any task. It also keeps goals, which Kinetix has none of.",
        {WINDOWS: (("jax.lax.stop_gradient(hist).astype(jnp.bfloat16)", "jax.lax.stop_gradient(hist).astype(jnp.float32)"),
                   ("jax.lax.stop_gradient(goal).astype(jnp.bfloat16)", "jax.lax.stop_gradient(goal).astype(jnp.float32)")),
         TARGETS: (("hist=jnp.zeros((k, horizon, n, hist_dim), jnp.bfloat16)", "hist=jnp.zeros((k, horizon, n, hist_dim), jnp.float32)"),
                   ("goal=jnp.zeros((k, horizon, n, goal_dim), jnp.bfloat16)", "goal=jnp.zeros((k, horizon, n, goal_dim), jnp.float32)"))}),
    "rounded-policy": Arm(
        "Is it the mismatch between acting and fitting, or the lost precision?",
        # The policy rounds its own observations, so it acts on exactly what the regression stores.
        # The value is rounded and the gradient passes straight through. Added after the first Cartpole study.
        {ACTOR: (("            x = jnp.concatenate([hist, goal], -1)\n",
                  "            x = jnp.concatenate([hist, goal], -1)\n"
                  "            x = x + jax.lax.stop_gradient(jax.lax.reduce_precision(x, 8, 7) - x)\n"),)}),
    "no-critic": Arm(
        "Does removing every bootstrapped value from the actor objective help?",
        {WINDOWS: (("            acc = acc + gam * surv * r_a\n",
                    "            v2_critic, v2 = v2, jnp.zeros_like(v2)\n            acc = acc + gam * surv * r_a\n"),
                   ("v2=jax.lax.stop_gradient(v2), index", "v2=jax.lax.stop_gradient(v2_critic), index"),
                   ("        v_h = V(state)\n", "        v_h = jnp.zeros(n)\n"))}),
    "long-window": Arm(
        "Does a longer differentiable window at equal transitions per update help?",
        overrides=("learner.window.horizon=32", "learner.num_envs=128")),
    "centered-inputs": Arm(
        "Does the released learner stay stable if inputs that never change are 0?",
        # A change to the task, not to the learner. See playgrad.transfer.CenteredTask.
        overrides=("task.family=playgrad_kinetix_centered",)),
    "half-step": Arm(
        "Does halving the action-target step prevent destructive updates?",
        overrides=("learner.targets.step_rms=0.05",)),
}
# Compared with fp32-targets, the recipe of all current runs. A change to where training starts, not to the learner or the level.
ARMS["demo-starts"] = Arm(
    "Does the learner win a level if half of its training episodes start along a hand-written controller's winning run?",
    patches=ARMS["fp32-targets"].patches, overrides=("task.family=playgrad_kinetix_demo_starts",))
# Compared with demo-starts, one change: the noise added to every action in training. .8 is what Kinetix's PPO had on the motor when it learned Car-Ramp.
ARMS["demo-starts-noise"] = Arm(
    "Does the learner win from the same starts if its training noise is .8 in place of .2?",
    patches=ARMS["demo-starts"].patches, overrides=(*ARMS["demo-starts"].overrides, "learner.window.act_noise=0.8"))
# Compared with demo-starts, the settings of Kinetix's PPO. Many changes at once: a win shows that settings are enough, not which one.
ARMS["demo-starts-ppo-settings"] = Arm(
    "Does the learner win from the same starts with every setting of Kinetix's PPO that it can take over?",
    patches={
        # PPO has raw inputs: the statistics stay at mean 0 and variance 1. The library still clips inputs to +-10
        TRAINER: (("            cnorm = critic_mod.update_norm(cnorm, xs.reshape(-1, xs.shape[-1]), C.norm_rate, C.norm_kind)\n", ""),),
        # PPO counts running out of time as the end
        WINDOWS: (*ARMS["demo-starts"].patches[WINDOWS],
                  ("            v2 = jnp.where(jnp.isfinite(v2), v2, 0.0)\n", "            v2 = jnp.where(jnp.isfinite(v2) & ~trunc, v2, 0.0)\n")),
        TARGETS: ARMS["demo-starts"].patches[TARGETS]},
    overrides=(*ARMS["demo-starts-noise"].overrides, "learner.gamma=0.995", "learner.critic.lam=0.9",
               "learner.targets.clip=0.0",  # PPO has no cap on a sample's weight relative to the batch median
               "learner.actor.hidden=[128,128,128,128,128,128]", "learner.critic.hidden=[128,128,128,128,128,128]",
               'learner.actor.init="orthogonal"', 'learner.critic.init="orthogonal"',
               "learner.actor.out_scale=0.00707107", "learner.critic.out_scale=0.707107"))  # the library multiplies by sqrt(2)
# Compared with demo-starts-ppo-settings, one change: targets may reach 3 in place of 1. The physics limits a command to 1 after the noise is added, so a policy
# capped at 1 plays full drive only half of the time. PPO has no cap and reached 3.6.
ARMS["demo-starts-ppo-uncapped"] = Arm(
    "Does the learner win with PPO's settings if its commands may drown out the noise, as PPO's do?",
    patches=ARMS["demo-starts-ppo-settings"].patches,
    overrides=(*ARMS["demo-starts-ppo-settings"].overrides, "learner.targets.action_bound=3.0"))
# Compared with demo-starts-ppo-uncapped, one change: where the improvement direction comes from.
ARMS["demo-starts-ppo-trial"] = Arm(
    "Do the slopes through the physics hurt? The same learner, with trial and error in their place.",
    patches={
        TRAINER: (*ARMS["demo-starts-ppo-uncapped"].patches[TRAINER],
                  ("                actor, buf, gnorm, at_stats = tgt_update(",
                   "                from playgrad.stability.trial import signal\n"
                   "                seen = critic_mod.normalize(cnorm, outs['cobs_pre'].reshape(-1, outs['cobs_pre'].shape[-1]), C.norm_eps)\n"
                   "                gd = signal(gd, outs, crit_apply(critic, seen).reshape(outs['r'].shape), L.gamma, C.lam)\n"
                   "                actor, buf, gnorm, at_stats = tgt_update("),
                  ('            for k in ("hist", "goal", "a_pi", "symw", "group", "a_shift"):\n',
                   '            for k in ("hist", "goal", "a_pi", "a_noise", "symw", "group", "a_shift"):\n')),
        WINDOWS: (*ARMS["demo-starts-ppo-uncapped"].patches[WINDOWS],
                  ('                out["a_pi"] = jax.lax.stop_gradient(a_pi)\n',
                   '                out["a_pi"], out["a_noise"] = jax.lax.stop_gradient(a_pi), jax.lax.stop_gradient(a - a_pi)\n')),
        TARGETS: ARMS["demo-starts-ppo-uncapped"].patches[TARGETS]},
    overrides=ARMS["demo-starts-ppo-uncapped"].overrides)
# Which change was needed? The two arms that never won, each with only the cap raised.
ARMS["demo-starts-uncapped"] = Arm(
    "Does NablaPO's own recipe, noise .2, win from these starts once its targets may reach 3?",
    patches=ARMS["demo-starts"].patches, overrides=(*ARMS["demo-starts"].overrides, "learner.targets.action_bound=3.0"))
ARMS["demo-starts-noise-uncapped"] = Arm(
    "The same with noise .8.",
    patches=ARMS["demo-starts-noise"].patches, overrides=(*ARMS["demo-starts-noise"].overrides, "learner.targets.action_bound=3.0"))
# Compared with demo-starts-ppo-uncapped, one change: no hint. Every episode starts normally, as in Kinetix.
ARMS["normal-starts-ppo-uncapped"] = Arm(
    "Does the learner win without any help from the winning run?",
    patches=ARMS["demo-starts-ppo-uncapped"].patches,
    overrides=tuple(x for x in ARMS["demo-starts-ppo-uncapped"].overrides if not x.startswith("task.family")))
# Compared with fp32-targets, one change each. No hint: every episode starts normally.
ARMS["uncapped"] = Arm(
    "Does NablaPO's own recipe win a level that needs full power once its targets may reach 3?",
    patches=ARMS["fp32-targets"].patches, overrides=("learner.targets.action_bound=3.0",))
# Compared with uncapped, one change: action noise .8 in place of .2.
ARMS["uncapped-noise"] = Arm(
    "Does NablaPO's own recipe find a win that needs a detour by itself when it tries more?",
    patches=ARMS["fp32-targets"].patches, overrides=(*ARMS["uncapped"].overrides, "learner.window.act_noise=0.8"))
# Compared with uncapped-noise, one change: the games start at different ages, as in NablaPO's own code (playgrad/transfer.py, SpreadStartEnv).
ARMS["uncapped-noise-spread"] = Arm(
    "Does the learner keep a win it finds if the games do not all run in step?",
    patches=ARMS["fp32-targets"].patches, overrides=(*ARMS["uncapped-noise"].overrides, "task.family=playgrad_kinetix_spread_starts"))
# Compared with uncapped-noise-spread, one change: random pushes that last 40 decisions (playgrad/transfer.py, LongTriesEnv).
ARMS["uncapped-noise-spread-tries"] = Arm(
    "Does the learner find a win that needs a detour if it sometimes tries one push for a while?",
    patches=ARMS["fp32-targets"].patches, overrides=(*ARMS["uncapped-noise"].overrides, "task.family=playgrad_kinetix_long_tries"))
# The sweep of 2026-12-30. Each differs from uncapped-noise-spread-tries in one thing (docs/stability-journal.md).
_TRIES = ARMS["uncapped-noise-spread-tries"]
# As many decisions and updates as before: 128 games of 32 decisions in place of 512 of 8.
ARMS["tries-window32"] = Arm("Is the window too short to carry a win back to the moves that made it?",
                             patches=_TRIES.patches, overrides=(*_TRIES.overrides, "learner.window.horizon=32", "learner.num_envs=128"))
# NablaPO's own option (configs/tech/replay_starts.toml). 512 extra games with the window's noise fill the memory, 2.5 decisions each per
# update. So an update costs 5,376 decisions in place of 4,096, and the run gets fewer updates.
ARMS["tries-replay"] = Arm("Does it help to practise from states reached during the last few hundred updates, not only from where the games are now?",
                           patches=_TRIES.patches, overrides=(*_TRIES.overrides, "learner.collector.replay_steps=1000", "learner.collector.envs=512",
                                                              "learner.collector.noise=0.8", "learner.collector.utd=0.4", "sampler.start=uniform"))
ARMS["tries-own-wins"] = Arm(
    "Does the learner keep a win if half of its new games start along the games it has won itself?",
    patches={**_TRIES.patches, TRAINER: (
        ("        col_acc, col_terms, hist_rows = 0.0, [], []\n",
         "        col_acc, col_terms, hist_rows = 0.0, [], []\n"
         "        from playgrad.stability.own_wins import OwnWins\n"
         "        own_wins = OwnWins(env, W.horizon, state, out)\n"),
        ("                actor, st_a, state, outs, loss, gnorm, buf, stats = ja(actor, st_a, critic, cnorm, state, pool, ptr,\n"
         "                                                                      probs, k1, tables, buf)\n",
         "                window_start = state\n"
         "                actor, st_a, state, outs, loss, gnorm, buf, stats = ja(actor, st_a, critic, cnorm, state, pool, ptr,\n"
         "                                                                      probs, k1, tables, buf)\n"
         "                own_wins.update(window_start, outs)\n"),
        ("                probs = j_pool(jax.random.fold_in(k2, 11), tables)\n",
         "                probs = own_wins.mix(j_pool(jax.random.fold_in(k2, 11), tables), jax.random.fold_in(k2, 12))\n"))},
    overrides=_TRIES.overrides)
ARMS["tries-mixed"] = Arm("Is a push of 40 decisions special, or do mixed lengths do as well?",
                          patches=_TRIES.patches, overrides=(*ARMS["uncapped-noise"].overrides, "task.family=playgrad_kinetix_mixed_tries"))
# Compared with uncapped-noise-spread, one change: cap 2 in place of 3. The lowest cap tried at which noisy games can still be won on
# Swing-Up, and noise .8 turns round a motor held at the cap .6% of the time in place of .009% (docs/stability-journal.md).
ARMS["cap2-noise-spread"] = Arm(
    "Does a policy that parks with a command at the cap get out if noise can still turn the motor round?",
    patches=ARMS["fp32-targets"].patches, overrides=(*[o for o in ARMS["uncapped-noise-spread"].overrides if "action_bound" not in o], "learner.targets.action_bound=2.0"))
# Compared with uncapped, one change: the cap follows the training noise, 1 + 2 x .2, in place of 3.
ARMS["cap-noise"] = Arm(
    "Does the recipe learn as well when its targets may exceed full power only by twice the training noise?",
    patches=ARMS["fp32-targets"].patches, overrides=("learner.targets.action_bound=1.4",))
ARMS["thruster-slope"] = Arm(
    "Does it cost a level that a thruster has no slope while it is off?",
    patches=ARMS["fp32-targets"].patches, overrides=("task.family=playgrad_kinetix_thruster_slope",))

PROBES = (
    ('        logf = open(out / "log.jsonl", "a")\n',
     '        self.observer.setup(locals())\n        logf = open(out / "log.jsonl", "a")\n'),
    ("            key, k1, k2 = jax.random.split(key, 3)\n",
     "            self.observer.before(it, locals())\n            key, k1, k2 = jax.random.split(key, 3)\n"),
    ("            jax.block_until_ready(critic)\n",
     "            jax.block_until_ready(critic)\n            self.observer.after(it, locals())\n"),
)


def rewrite(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise RuntimeError(f"Upstream source drift: {text.count(old)} matches for {old!r}")
        text = text.replace(old, new)
    return text


def sources(name, probes=True):
    """{module: patched source} for one arm."""
    patches = {m: list(p) for m, p in ARMS[name].patches.items()}
    if probes:
        patches.setdefault(TRAINER, []).extend(PROBES)
    out = {}
    for module, pairs in patches.items():
        origin = importlib.util.find_spec(module).origin
        with open(origin, encoding="utf-8") as f:
            out[module] = rewrite(f.read(), pairs)
    return out


def install(name, probes=True):
    """Import the patched modules under their upstream names. Call once, before importing the trainer."""
    patched = sources(name, probes)
    if any(m in sys.modules for m in (TRAINER, WINDOWS, TARGETS, ACTOR)):
        raise RuntimeError("Learner modules were imported before the ablation")
    for module in sorted(patched, reverse=True):  # windows, trainer, targets: resolve dependencies below
        spec = importlib.util.find_spec(module)
        mod = importlib.util.module_from_spec(spec)
        mod.__dict__["__patched__"] = name
        sys.modules[module] = mod
        setattr(importlib.import_module(module.rpartition(".")[0]), module.rpartition(".")[2], mod)
    for module in (ACTOR, WINDOWS, TARGETS, TRAINER):
        if module in patched:
            mod = sys.modules[module]
            exec(compile(patched[module], mod.__spec__.origin + f"[{name}]", "exec"), mod.__dict__)
    return patched
