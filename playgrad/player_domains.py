"""Player-1 gameplay domain streams. Visual styling remains outside the state adapter."""

from dataclasses import dataclass

from playgrad import runtime
from playgrad.threed.core import RNG, domain, wrap


@dataclass(frozen=True)
class Domain:
    name: str
    master: int
    perturbed: bool

    def stream(self, name):
        return domain(self.master, self.name + "__" + name, 0)

    def template(self, fallback, choices):
        return (
            choices[self.stream("layout").state % len(choices)]
            if self.perturbed
            else fallback
        )


def parse(seed, options):
    domains = {}
    for name in ("camera", "scene", "appearance"):
        key = "domain_" + name
        if key + "_profile" in options or key + "_seed" in options:
            profile = options.pop(key + "_profile", "default")
            master = options.pop(key + "_seed", domain(seed, name, 0).state)
            if profile not in ("default", "perturbed"):
                raise ValueError(f"unknown {name} profile")
            if type(master) is not int or not 0 <= master < 2**32:
                raise ValueError(f"{name} seed must be uint32")
            domains[name] = Domain(name, master, profile == "perturbed")
    return domains


def _camera(s, cam):
    if not cam:
        return
    s["camera_seed"] = cam.master
    if cam.perturbed:
        rig = cam.stream("rig")
        s.update(
            height_scale=rig.uniform(0.9, 1.1),
            distance_scale=rig.uniform(0.85, 1.15),
            pitch_offset=rig.uniform(-0.05, 0.05),
            fov_offset=cam.stream("projection").uniform(-8, 8),
        )


def _orientation(cam, limit):
    if not cam or not cam.perturbed:
        return (0.0, 0.0)
    rng = cam.stream("orientation")
    return rng.uniform(-limit, limit), rng.uniform(-0.05, 0.05)


def apply(task, seed, difficulty, s, domains):
    """Apply profiles to a validated fresh episode, without mutating shared layouts."""
    scene, cam = domains.get("scene"), domains.get("camera")
    if not scene and not cam and not task.endswith("_drive_lane"):
        return s
    entity = scene.stream("entity_spawn") if scene else None
    player = scene.stream("player_spawn") if scene else None
    layout = scene.stream("layout") if scene else None
    if task == runtime.AIM:
        import jax.numpy as jnp

        from .aim import U

        initial = runtime.aim_ops()[0](U(seed), U(entity.state if entity else seed))
        initial = initial._replace(
            view=initial.view + jnp.array(_orientation(cam, 0.1))
        )
        fov = cam.stream("projection").uniform(-8, 8) if cam and cam.perturbed else 0.0
        return runtime.aim_state(initial, difficulty=difficulty, fov_offset=fov)
    if task.startswith("player1/base_2d"):
        if scene:
            if task == runtime.AIM2D:
                from . import aim2d

                s = aim2d.scene_reset(
                    layout.state, entity.state, difficulty, scene.perturbed
                )
            elif task == runtime.CRAFT:
                from . import craft

                s = craft.reset(entity.state, difficulty)
                s["template"] = scene.template(
                    "bench_left", ["bench_right", "inventory_upper", "book_right"]
                )
            elif task.endswith("lane_collect"):
                if scene.perturbed:
                    s["player"]["x"] = 391 + 100 * player.choice(range(4))
                s["rng"] = entity.state
            elif task.endswith("arcade_planar"):
                from .twod import setup_arcade

                setup_arcade(s, (layout.state, scene.perturbed), player)
                s["rng"] = entity.state
            elif task.endswith("aim_arena"):
                from .player_layouts import floor
                from .twod.aim_arena import setup

                setup(s, layout, floor(layout.state, scene.perturbed, True), entity)
                s["rng"] = entity.state
            elif task.endswith("platform"):
                from .twod.platform import route, setup

                s.update(
                    route=route(layout.state, scene.perturbed),
                    layout_rng=layout.state,
                    level=-1,
                )
                setup(s, entity)
                s["rng"] = entity.state
            elif task.endswith("planar_wasd"):
                from .twod.drive_planar_wasd import setup

                s["track_scale"] = scene.template(
                    [1.0, 1.0], [[0.87, 0.90], [1.0, 0.86], [0.92, 0.98]]
                )
                s["lap"] = -1
                setup(s, layout)
                s["rng"] = layout.state
            else:
                raise ValueError(f"unsupported scene for {task}")
        if cam and cam.perturbed:
            s["zoom"] = cam.stream("projection").uniform(0.8, 1.0)
        return s

    from .threed import GAMES

    _camera(s, cam)
    r = entity or RNG(seed or 0x6D2B79F5)
    if task.endswith("_movement"):
        if scene and scene.perturbed:
            from .threed.movement import barriers

            s["barriers"] = barriers(layout)
        GAMES[s["game"]].reset(s, r, player)
        yaw, pitch = _orientation(cam, 0.2)
        s.update(yaw=wrap(s["yaw"] + yaw), pitch=s["pitch"] + pitch)
    elif task.endswith("_drive_lane"):
        appearance = domains.get("appearance")
        if appearance:
            s["spin_rng"] = appearance.stream("palette").state
        if scene:
            s["legacy_rng"] = seed or 0x6D2B79F5
        GAMES[s["game"]].reset(s, r)
        if scene and scene.perturbed:
            from .threed.lane import CENTERS

            s["x"] = player.choice(CENTERS)
    elif task.endswith("_drive"):
        if scene:
            s["shape"] = scene.template(
                [43, 26, 1.35, 4.0],
                [[48, 30, 0.62, 6.0], [40, 24, 1.8, 3.0], [46, 28, 1.1, 5.3]],
            )
            r = layout
        GAMES[s["game"]].reset(s, r)
    elif task.endswith("_chase"):
        if scene and scene.perturbed:
            from .threed.chase import neighborhood

            s["boxes"] = neighborhood(layout)
        GAMES[s["game"]].reset(s, r, player)
    elif scene:
        s["scene_seed"] = scene.master
        GAMES[s["game"]].reset(s, r, player, layout if scene.perturbed else None)
    else:
        GAMES[s["game"]].reset(s, r)
    s["rng"] = r.state
    return s
