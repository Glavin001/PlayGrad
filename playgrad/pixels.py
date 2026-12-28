"""RGB-only observations from the local viewer.

The offline renderer runs once in the project's Playwright environment. Its
input is the state immediately before a decision. It never receives the action
to be predicted, and its output is only RGB. The separate process also keeps
Chromium out of the simulator and independent inference environments.
"""

import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZE = 96
BATCH = 24
MODE = {
    "player1/base_2d_aim": "gallery",
    "player1/base_3d_aim": "aim",
    "player1/base_2d_ui_crafting": "craft",
    "kinetix/s/h4_thrust_aim": "thrust",
}


def config(task):
    mode = MODE.get(task)
    if not mode:
        mode = (
            "level"
            if task.startswith("kinetix/")
            else "twod"
            if "/base_2d_" in task
            else "threed"
        )
    width, height = {
        "thrust": (500, 500),
        "level": (500, 500),
        "craft": (1280, 720),
        "gallery": (1138, 640),
        "twod": (1600, 900) if task.endswith("drive_planar_wasd") else (1138, 640),
    }.get(mode, (960, 540))
    if task in (
        "player1/base_3d_movement",
        "player1/base_3d_drive_lane",
        "player1/base_3d_navigate_chase",
    ):
        width, height = 822, 463
    return {"mode": mode, "width": width, "height": height}


def scene_for(task):
    from playgrad import runtime

    if task not in runtime.TASKS and task not in runtime.LEVELS:
        raise ValueError(f"Unknown task {task}")
    if not task.startswith("kinetix/"):
        return None
    level = runtime.level(task)
    scene = level.scene["env_state"]
    return {
        **{name: scene[name] for name in ("polygon", "circle", "joint", "thruster")},
        "moving": [b["id"] for b in level.moving],
    }


class Renderer:
    """Reuse one page across task changes. Compact book view is opt-in."""

    def __enter__(self):
        self.task = None
        self.proc = subprocess.Popen(
            [
                str(ROOT.parent / ".venv-player/bin/python"),
                str(Path(__file__).resolve()),
                "--worker",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            self.chromium = self._receive()["chromium"]
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def _receive(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(
                "Offline renderer stopped. Check the Playwright installation."
            )
        result = json.loads(line)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(result["error"])
        return result

    def frames(self, task, states, *, book=False):
        import numpy as np

        if book and (
            MODE.get(task) != "craft"
            or any(not s["book_open"] or not s["grid_size"] for s in states)
        ):
            raise ValueError(
                "Compact recipe view requires an open workbench or inventory book"
            )
        if any(
            s.get("game", task.split("/")[-1]) != task.split("/")[-1] for s in states
        ):
            raise ValueError("Task and state must agree")
        output = np.empty((len(states), SIZE, SIZE, 3), dtype=np.uint8)
        for start in range(0, len(states), BATCH):
            chunk = states[start : start + BATCH]
            job = {"states": chunk, "book": book}
            if self.task != task:
                job["config"] = config(task)
                job["scene"] = scene_for(task)
            self.proc.stdin.write(
                json.dumps(job, allow_nan=False, separators=(",", ":")) + "\n"
            )
            self.proc.stdin.flush()
            result = self._receive()
            if len(result) != len(chunk):
                raise RuntimeError("Incorrect number of frames returned")
            for j, data in enumerate(result, start):
                rgb = base64.b64decode(data, validate=True)
                output[j] = np.frombuffer(rgb, dtype=np.uint8).reshape(SIZE, SIZE, 3)
            self.task = task
        return output

    def frame(self, task, state, *, book=False):
        return self.frames(task, [state], book=book)[0]

    def trajectory(self, task, state, actions):
        """Yield RGB before each action and the resulting observation in order.

        A terminal observation is still returned for the final applied action.
        Labels are never passed to the renderer.
        """
        from playgrad import runtime

        before = self.frame(task, state)
        for action in actions:
            if state["terminated"] or state["truncated"]:
                break
            state = runtime.step(task, state, action)
            after = self.frame(task, state)
            yield before, action, after
            before = after


JS = """
async ({states,book,config,scene:layout})=>{
  if(config){
    mode=config.mode;scene=layout;
    canvas.width=config.width;canvas.height=config.height;
  }
  canvas.dataset.book=String(book);
  const dst=document.createElement('canvas');
  dst.width=dst.height=96;
  const pen=dst.getContext('2d',{willReadFrequently:true});
  pen.imageSmoothingQuality='high';
  // Compact Kinetix renders sample solid bodies at pixel centers. A wide
  // averaging filter erases thin links and the exposed part of small wheels.
  // The archived thrust pilot retains its original continuous RGB transform.
  pen.imageSmoothingEnabled=mode!=='level';
  const paint=({aim,gallery,craft,thrust,level:thrust,twod:drawPlayer,threed:drawPlayer})[mode];
  // Serialize frame decodes because the batch shares both canvases.
  const frames=[];
  for(const s of states){
    // No inspector, controls or prior thrust value enter this observation.
    branches=[[{state:s,action:null}]];index=branch=0;
    ctx.reset();paint(s);
    if(book){
      pen.fillStyle='#101c34';pen.fillRect(0,0,96,96);
      pen.drawImage(canvas,858,580,125,95,32,0,32,16);
      for(let i=0;i<s.book.length;i++){
        const col=i%3,row=Math.floor(i/3);
        pen.drawImage(canvas,858+col*131,75+row*101,125,95,col*32,(row+1)*16,32,16);
      }
    }else if(mode==='threed'&&(s.goal||s.coins||s.target)){
      await drawMovementObservation(pen,canvas);
    }else pen.drawImage(canvas,0,0,96,96);
    const pixels=pen.getImageData(0,0,96,96).data;
    const rgb=new Uint8Array(96*96*3);
    for(let i=0,j=0;i<pixels.length;i+=4){
      rgb[j++]=pixels[i];rgb[j++]=pixels[i+1];rgb[j++]=pixels[i+2];
    }
    frames.push(btoa(String.fromCharCode(...rgb)));
  }
  return frames;
}
"""


def worker():
    from playwright.sync_api import Error, sync_playwright

    source = (ROOT / "viewer.html").read_text()
    # Evaluate only declarations and drawing functions, stopping before UI
    # startup. All code comes from pinned local workspace files.
    library = source.split("<script>", 1)[1].split("function draw(){", 1)[0]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--disable-background-networking", "--disable-gpu"]
        )
        page = browser.new_page(offline=True, service_workers="block")
        page.route("**/*", lambda route: route.abort())
        page.set_content('<canvas data-public="true"></canvas>')
        page.add_script_tag(content=library)
        for package in ("twod", "threed"):
            page.add_script_tag(content=(ROOT / package / "renderer.js").read_text())
        print(json.dumps({"chromium": browser.version}), flush=True)
        for line in sys.stdin:
            try:
                result = page.evaluate(JS, json.loads(line))
            except Error as exc:
                result = {"error": str(exc)}
            print(json.dumps(result), flush=True)
        browser.close()


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    worker()
