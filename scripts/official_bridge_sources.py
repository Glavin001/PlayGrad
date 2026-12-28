"""Line-resolved audit of the continuous Kinetix to NablaPO boundary."""

from pathlib import Path

from playgrad.files import read, sha, write

K = "upstream/Kinetix/kinetix/"
P = "upstream/Kinetix/experiments/ppo.py"
E = K + "environment/env.py"
N = "upstream/NablaPO/src/nablapo/"
W = N + "core/windows.py"
B = "playgrad/official_bridge.py"
G = "playgrad/gpu_task.py"
F = "playgrad/family_task.py"
H = "reports/modal/dense-nablapo-93/task/config.resolved.toml"
O = Path("reports/official/bridge")


def audit():
    pins = {}
    for row in Path("locks/sources.txt").read_text().splitlines():
        slug, rev = row.split()
        root = Path("upstream") / slug.split("/")[1]
        if slug.endswith("Player-1"):
            continue
        head = (root / ".git/HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head.removeprefix("ref: ")
            head = (root / ".git" / ref).read_text().strip()
        if head != rev:
            raise ValueError(f"{root} HEAD differs from lock")
        pins[str(root)] = rev

    files = {}
    records = []

    def add(topic, kind, text, *spans):
        refs = []
        for name, start, end in spans:
            lines = Path(name).read_text().splitlines()
            if not 1 <= start <= end <= len(lines):
                raise ValueError((topic, name, start, end, len(lines)))
            files[name] = sha(name)
            refs.append({"path": name, "first": start, "last": end})
        records.append({"topic": topic, "kind": kind, "finding": text, "sources": refs})

    add(
        "controls",
        "upstream",
        "Box [-1,1] has four motor and two thrust channels. No-op is zero. Random sampling folds negative thrust positive. Processing clips motors to [-1,1] and thrust to [0,1] after indexing by binding. Auto motors request +1.",
        (K + "environment/spaces.py", 163, 190),
        (K + "environment/utils.py", 54, 65),
        (K + "environment/env_state.py", 42, 51),
    )
    add(
        "controls",
        "historical_choice",
        "H4 sends clip((a+1)/2,0,1) to binding 4 only. Family scatters structurally active outputs and shifts only thrust. Thus raw zero gives half thrust on these channels. Scale in normalized units differs from native by a factor of two for unsaturated thrust.",
        (G, 45, 58),
        (G, 94, 102),
        (F, 86, 94),
        ("playgrad/families.py", 34, 45),
    )
    add(
        "controls",
        "bridge",
        "All six native channels feed Level.controls once. Bound actions expose full device requests separately. The action origin is zero with a unit target metric.",
        (B, 30, 45),
        (B, 60, 88),
        ("playgrad/levels.py", 218, 257),
    )
    add(
        "binding_mask",
        "upstream",
        "Kinetix PPO marks active non-fixed joints and active thrusters. This mask weights the disentangled entropy diagnostic only. Log probability, total loss entropy and stepping still use the sampled actions.",
        (K + "data/bc_utils.py", 124, 153),
        (P, 279, 301),
        (P, 389, 403),
    )
    add(
        "metric",
        "upstream",
        "NablaPO action_scale weights the RMS of live gradients for target displacement. It does not rescale simulator input. Positive action_bound clips targets about the clipped actor mean and includes out-of-range rows. It does not implement the asymmetric native thrust minimum.",
        (N + "tasks/api.py", 84, 106),
        (N + "core/targets.py", 90, 119),
        (H, 87, 89),
    )
    add(
        "observation",
        "upstream",
        "Native flat and padded renderers expose distinct ranks. Entity observation contains four object tensors, four active masks, four-channel attention, and two index arrays. Contact attention derives from accumulated manifolds.",
        (E, 350, 365),
        (K + "render/renderer_symbolic_flat.py", 58, 144),
        (K + "render/renderer_symbolic_entity.py", 20, 143),
    )
    add(
        "observation",
        "required_adapter",
        "TaskEnv actor needs history and goal vectors and critic needs its own vector. The bridge retains native typed observe(), supplies one history frame with zero-length goal and the same critic input, and flattens in field order only at that boundary. Final substep manifolds supply directed attention.",
        (N + "tasks/api.py", 26, 48),
        (B, 48, 58),
        (B, 86, 133),
        ("playgrad/observations.py", 52, 108),
    )
    add(
        "observation",
        "historical_choice",
        "H4 uses four relative coordinates. Family uses four coordinates per goal pair plus sin/cos rotation and three velocities per moving shape. Both specify running actor normalization. Neither is native symbolic or pixel input.",
        (G, 15, 17),
        (G, 48, 58),
        (F, 97, 107),
        (F, 158, 174),
    )
    add(
        "reset",
        "upstream",
        "An explicit override precedes reset_function. With neither, reset raises. Factory auto_reset defaults true, so a completed step selects fresh observation and state while keeping transition reward, done and info. Standard training wraps this with LogWrapper.",
        (E, 54, 91),
        (E, 312, 320),
        (E, 365, 373),
        (K + "util/train_utils.py", 73, 84),
    )
    add(
        "metric",
        "upstream",
        "LogWrapper stores completed returns and lengths until another completion, sets returned_episode_solved from GoalR and counts global steps. Official PPO aggregates only completed episodes. A dense positive reward alone is not success.",
        (K + "environment/wrappers.py", 32, 72),
        (P, 551, 560),
        (E, 229, 240),
    )
    add(
        "time",
        "upstream",
        "The class default frame_skip is 1. The H4 level specifies 2 physics steps at 1/60 s per decision. The environment increments time once and ends at 256 decisions. The learner discounts per decision.",
        (K + "environment/env_state.py", 27, 51),
        (K + "levels/s/h4_thrust_aim.json", 1, 1),
        ("fixtures/h4-scene.json", 15, 16),
        ("fixtures/h4-scene.json", 738, 738),
        (E, 124, 141),
        (W, 170, 183),
    )
    add(
        "reward",
        "upstream",
        "Products of active roles 2 and 3 signal goal and hazard for polygon-polygon, circle-polygon and circle-circle contacts. Hazard wins ties. All substeps execute. The first event controls score and distance, or the final distance if no event occurs. Add scale times previous minus current summed goal distance, skipping the -1 sentinel and non-finite increments. Done sets distance back to -1.",
        (E, 110, 165),
        (E, 187, 240),
    )
    add(
        "physics",
        "historical_choice",
        "CUDA Engine decodes detached contact pairs, supplements omitted scoring overlaps and propagates poses through NablaEngine VJP. PlanarEngine requests free motion from NablaEngine then solves planar contacts and joints in JAX. Both share Level action and reward rules. This is source inspection, not new device evidence.",
        ("upstream/NablaEngine/src/nablaengine/jax_ffi.py", 2482, 2494),
        ("playgrad/engine.py", 69, 77),
        ("playgrad/engine.py", 92, 142),
        ("playgrad/planar_engine.py", 31, 92),
        ("playgrad/levels.py", 196, 210),
    )
    add(
        "physics",
        "bridge",
        "Local forward comparison uses CPU MuJoCo plus planar constraints. The batched VJP probe separately uses a closed-form free step with those constraints. The bridge consumes the PlanarStepper manifold tape. For flat or padded observations a raw Engine can step directly without the packed trace.",
        ("scripts/planar_probe.py", 17, 34),
        ("playgrad/planar.py", 208, 243),
        (B, 136, 171),
    )
    add(
        "stop_gradient",
        "required_adapter",
        "Kinetix detaches its returned observation and state, not the separate scalar reward. Retaining these stops prevents pathwise interdecision derivatives. Live propagation is required only for BPTT through the physical state. The bridge defaults to native detachment and makes live propagation explicit.",
        (E, 153, 164),
        (B, 140, 169),
        (W, 147, 186),
        (W, 207, 225),
    )
    add(
        "termination",
        "required_adapter",
        "Kinetix has one done for events, any NaN in EnvState or timeout. Its PPO uses next_done to suppress both GAE recurrence and bootstrapping. NablaPO requires separate masks. The bridge gives event or NaN precedence over timeout, detects NaN on represented fields only and holds prior ended rows with zero transition reward.",
        (E, 137, 155),
        (P, 327, 348),
        (N + "tasks/api.py", 100, 110),
        (B, 133, 181),
    )
    add(
        "termination",
        "historical_choice",
        "ThrustControl uses event termination and a mutually exclusive time limit. Family inherits these. Neither reproduces Kinetix’s all-field NaN scan. Both freeze ended rows and mask native reward only if the preceding state ended. Explicit alignment/progress surrogates are distinct objectives.",
        (G, 62, 102),
        (F, 146, 149),
        (F, 178, 211),
    )
    add(
        "reset",
        "required_adapter",
        "NablaPO windows apply noise before step, compute next-state values before reset, then select reset rows. A separate episode cap also enters done. A terminal never bootstraps. A timeout bootstraps the selected next or pre value. mask_after_done gates subsequent objective contributions but rollout and critic records continue. restart_value controls the value of a newly reset final state.",
        (W, 129, 186),
        (W, 207, 225),
        (N + "core/config.py", 12, 36),
    )
    add(
        "critic",
        "upstream",
        "TD(lambda) stops cross-episode recurrence on done, retaining v2 for timeouts only among ended rows. Critic regression can select pre- or post-transition features and applies its own normalized inputs. Windows detach records and final carried state.",
        (N + "core/critic.py", 9, 17),
        (N + "core/critic.py", 32, 58),
        (W, 181, 190),
        (W, 207, 225),
    )
    add(
        "protocol",
        "historical_choice",
        "Archived H4 dense NablaPO seed 93 uses 32 environments, eight decisions, gamma .99, pre-state regression, lambda .95, action noise .09, a target bound of one, 256 decisions, next-value truncation, mask_after_done false and restart_value false. This is a port recipe, not an upstream Kinetix bench default.",
        (H, 4, 12),
        (H, 32, 38),
        (H, 87, 104),
    )
    add(
        "reset",
        "historical_choice",
        "H4 samples generated gap variants. Family samples projected initial velocity variants. The bridge instead resets the supplied fixed scene and requires external reset selection, reproducing canonical override behavior on the checked levels.",
        (G, 89, 101),
        (G, 134, 151),
        (F, 127, 145),
        (B, 100, 119),
    )
    return {
        "pins": pins,
        "sha256": files,
        "records": records,
        "checks_sha256": sha(O / "checks.json"),
        "original_manifest_sha256": sha(O / "original/index.json"),
    }


if __name__ == "__main__":
    report = audit()
    assert read(O / "checks.json")["backend"] == "cpu"
    write(O / "sources.json", report)
