"""Compare moving visual headings and depth-tested Chase silhouettes in Player-1."""

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from playgrad.files import read, write
from reference.player_inputs import cmd, relative
from scripts.render_melee import OBSERVE

GAME = "base_3d_navigate_chase"
TASK = "player1/" + GAME
SEEDS = (42, 7, 23, 37, 57, 2078)
ACTIONS = (
    cmd("wait", 100),
    cmd(ms=100, mouse=relative(110, -15)),
    cmd(ms=100, mouse=relative(-110, 15)),
    cmd(ms=150, key_hold=["d"]),
    cmd(ms=150, key_hold=["a"]),
    cmd(ms=200, key_hold=["s"]),
    *(cmd(ms=200, key_hold=["w"]) for _ in range(5)),
    cmd(ms=100, mouse=relative(480, 0)),
    cmd(ms=200, key_hold=["w", "d"]),
    cmd(ms=200, mouse=relative(-480, 0)),
)
ROLES = ("player", "target")

# Keep the existing shadow texture fixed across removals. A cast shadow
# can remain visible even when the runner is outside the camera frustum.
MASK = """({player,target,hide})=>{
 const {renderer,scene,camera}=lastView;
 if(hide==="player"){
   const records={};
   scene.traverse(node=>{
     if(!node.userData.assetId)return;
     for(const [key,p] of Object.entries({player,target})){
       if(Math.hypot(node.position.x-p.x,node.position.z-p.z)<1e-6){
         if(records[key])throw Error("Ambiguous runner");
         records[key]={node,visible:node.visible,angle:Math.PI/2-node.rotation.y};
       }
     }
   });
   window.pair={records,auto:renderer.shadowMap.autoUpdate};
   renderer.shadowMap.autoUpdate=false;
 }
 const {records,auto}=pair;
 for(const [role,a] of Object.entries(records))a.node.visible=role!==hide&&a.visible;
 renderer.render(scene,camera);
 if(hide==="restored")renderer.shadowMap.autoUpdate=auto;
 return {player_angle:records.player.angle,target_angle:records.target.angle,
         avatar:records.player.visible, camera:camera.position.toArray()};
}"""


# First target reflection observed under idle controls in the port. Focused
# contact checks are kept separate from the fixed 90-frame movement panel.
IMPACTS = dict(zip(SEEDS, (97, 39, 43, 246, 22, 282), strict=True))


async def contacts(folder):
    from player1.gym import GymEnv

    rows = []
    async with GymEnv(GAME) as gym:
        await gym.reset(seed=42)
        await gym.page.evaluate(OBSERVE)
        for seed, tick in IMPACTS.items():
            await gym.reset(seed=seed)
            for dt in (round((tick - 1) * 1000 / 60), 17, 17):
                action = cmd("wait", dt)
                await gym.step(action)
                raw = await gym.page.evaluate("gameAPI.getState().game_state")
                entities = {e["type"]: e for e in raw["entities"]}
                runners = {k: entities[k] for k in ROLES}
                await gym.page.evaluate(MASK, {**runners, "hide": "player"})
                pose = await gym.page.evaluate(MASK, {**runners, "hide": "restored"})
                rows.append({"seed": seed, "command": action, **runners, **pose})
        clips = await gym.page.evaluate("""()=>{
          const clips={};
          lastView.scene.traverse(node=>{
            if(node.userData.animations?.length)clips[node.userData.assetId]=
              Object.fromEntries(node.userData.animations.map(a=>[a.name,a.duration]));
          });
          return clips;
        }""")
        write(folder / "contacts.json", {"rows": rows, "clips": clips})


def verify_contacts(data):
    from playgrad.player_episode import Episode

    env = Episode(TASK)
    for i, row in enumerate(data["rows"]):
        if i % 3 == 0:
            env.reset(row["seed"])
        state = env.step(row["command"])
        if not check(row, state) or state["ticks"] != IMPACTS[row["seed"]] + i % 3 - 1:
            raise ValueError("Unexpected target contact timing")


async def capture(folder):
    from PIL import Image
    from player1.gym import GymEnv

    records = {}
    async with GymEnv(GAME) as gym:
        await gym.reset(seed=42)
        await gym.page.evaluate(OBSERVE)
        for seed in SEEDS:
            for i, action in enumerate((None, *ACTIONS)):
                frame = await gym.step(action) if action else await gym.reset(seed=seed)
                key = f"{seed}-{i}"
                frame.image.save(folder / f"{key}-native.png")
                raw = await gym.page.evaluate("gameAPI.getState().game_state")
                entities = {e["type"]: e for e in raw["entities"]}
                runners = {k: entities[k] for k in ROLES}
                for role in (*ROLES, "restored"):
                    pose = await gym.page.evaluate(MASK, {**runners, "hide": role})
                    path = folder / f"{key}-native-{role}.png"
                    await gym.page.locator("#display").screenshot(path=path)
                with Image.open(path) as restored:
                    if (
                        restored.convert("RGB").tobytes()
                        != frame.image.convert("RGB").tobytes()
                    ):
                        raise ValueError("Original restore failed at " + key)
                records[key] = runners | pose
            print("Original", seed, flush=True)
            write(
                folder / "original.json",
                {"browser": gym.page.context.browser.version, "records": records},
            )


def replay():
    from scripts import render_lane

    return render_lane.replay(TASK, SEEDS, ACTIONS)


def difference(a, b):
    return abs(math.remainder(a - b, 2 * math.pi))


def check(source, state):
    player, target = source["player"], source["target"]
    return (
        max(
            abs(player["x"] - state["x"]),
            abs(player["z"] - state["z"]),
            difference(player["yaw"], state["yaw"]),
            abs(player["pitch"] - state["pitch"]),
            abs(target["x"] - state["target"][0]),
            abs(target["z"] - state["target"][1]),
            difference(target["heading"], state["heading"]),
            difference(source["target_angle"], state["target_visual_heading"]),
            difference(source["player_angle"], state["player_heading"]),
        )
        < 1e-7
    )


def omit(source, name, role):
    # Omit only the rendered body. Keep the camera, ground and geometry.
    fn = "figure" if name == "before" else "runner"
    start = "if(avatar&&chase)" if role == "player" else "if(chase)"
    hook = start + fn + "("
    if source.count(hook) != 1:
        raise ValueError("Expected one runner")
    return source.replace(hook, start + "false&&" + fn + "(")


def main():
    from scripts import render_lane

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if not args.cached:
            asyncio.run(capture(args.folder))
            asyncio.run(contacts(args.folder))
        render_lane.render(
            args.folder,
            json.load(sys.stdin),
            args.prior,
            task=TASK,
            roles=ROLES,
            remove=omit,
        )
        return
    states = replay()
    if not args.measure_only:
        args.folder.mkdir(parents=True, exist_ok=args.cached)
        subprocess.run(
            [
                ".venv-player/bin/python",
                __file__,
                str(args.folder),
                "--worker",
                "--prior",
                str(args.prior),
            ]
            + (["--cached"] if args.cached else []),
            env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
            input=json.dumps(states),
            text=True,
            check=True,
            timeout=480,
        )
    impact = read(args.folder / "contacts.json")
    verify_contacts(impact)
    render_lane.compare(
        args.folder,
        states,
        args.prior,
        args.dest or args.folder,
        task=TASK,
        roles=ROLES,
        seeds=SEEDS,
        actions=ACTIONS,
        validate=check,
        frames=(0, 2, 4, 6, 11),
        sheet_name="chase",
    )
    write((args.dest or args.folder) / "contacts.json", impact)


if __name__ == "__main__":
    main()
