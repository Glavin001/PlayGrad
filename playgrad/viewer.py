"""Local stateless inspector. The page owns history so forks never share mutable state."""
import base64
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playgrad import runtime

PILOTS = {runtime.AIM: "aim", runtime.THRUST: "thrust", runtime.CRAFT: "craft", runtime.AIM2D: "aim2d"}
RGB = {runtime.THRUST: "h4", runtime.AIM2D: "aim"}
ACTOR = Path("reports/visual-native/actor.npz")

# Only self-contained demos and the inspector's six dataset links are served.
PUBLICATIONS = {
    "/"+name: Path("reports")/name for name in (
        "kinetix.html", "critic.html", "edge.html", "dense.html", "official.html", "mistline/play.html", "coverage.json",
        "kinetix_matrix.json", "kinetix_matrix_long.json", "kinetix_sfl_original.json",
        "kinetix_sfl.json", "kinetix_sfl_prefix.json",
    )
}


def policies(task):
    """Offer only server-side checkpoints. The client cannot select file paths."""
    options = {}
    if task == runtime.THRUST:
        from .agent import thrust_choices
        for key,(label,run,step) in thrust_choices().items():
            if (run / f"ckpt/actor_{step:06d}.npz").is_file():
                options[key] = label
    elif task in runtime.LEVELS:
        from .agent import family_choices
        options = {k:v[0] for k,v in family_choices().get(task,{}).items()}
    elif task in PILOTS and (Path("reports/pilot") / PILOTS[task] / "evaluation.json").is_file():
        options["demo"] = "Task pilot"
    if task.startswith("player1/") and task in runtime.TASKS:
        for step in (8, 4, 0):
            if Path(f"reports/player-epoch/ckpt/actor_{step:06d}.npz").is_file():
                options[f"player-{step}"] = f"PPO · shared state · update {step}"
    if task in (*runtime.LEVELS, runtime.THRUST) and (Path("reports/level-epochs")/task/"ckpt/actor_000008.npz").is_file():
        options["local-ppo"] = "PPO · single level · CPU"
    if task in RGB and ACTOR.is_file():
        options["rgb"] = "Shared actor · RGB only"
    if task.startswith("kinetix/"):
        from .viewer_transfer import catalog
        options.update({key: value["label"] for key, value in catalog().get(task, {}).items()})
    return options


def rgb_action(data):
    """One stateless decision. No simulator state or caller-supplied features."""
    import numpy as np
    from .visual_loop import Actor, LAG, SHAPE

    if set(data) != {"task", "policy", "rgb"} or data["policy"] != "rgb":
        raise ValueError("The visual policy accepts only a task and RGB frames")
    schema = RGB[data["task"]]
    frames = data["rgb"]
    # H4 needs reset, current and five preceding frames. The gallery has no memory.
    if not isinstance(frames, list) or not 1 <= len(frames) <= (LAG+2 if schema == "h4" else 1):
        raise ValueError("Invalid RGB history")
    weights = ACTOR.read_bytes()
    expected = json.loads(ACTOR.with_name("evaluation.json").read_text())["sha256"]["actor.npz"]
    if sha256(weights).hexdigest() != expected:
        raise ValueError("Changed visual checkpoint")
    actor = Actor(BytesIO(weights), schema)
    for encoded in frames:
        image = np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8).reshape(SHAPE[schema])
        command = actor(image)
    return command


def has_pilot(task):
    return bool(policies(task))


@lru_cache(maxsize=6)
def _camera(task, scale):
    from .kinetix_pixels import Camera

    return Camera(runtime.level(task).scene, downscale=scale)


def camera_frame(task, state, scale):
    from PIL import Image

    if task != runtime.THRUST and task not in runtime.LEVELS:
        raise ValueError("Select a Kinetix task")
    if type(scale) is not int or scale not in (1, 4):
        raise ValueError("Choose full or training resolution")
    if type(state["step"]) is not int or state["step"] < 0:
        raise ValueError("Invalid frame number")
    camera = _camera(task, scale)
    frame = BytesIO()
    Image.fromarray(camera.rgb(state)).save(frame, "PNG", compress_level=1)
    return {"timestamp_s": state["step"] * camera.dt,
            "png": base64.b64encode(frame.getvalue()).decode("ascii")}


def server(task, host="0.0.0.0", port=8080):
    levels = runtime.LEVELS
    tasks = set(runtime.TASKS).union(levels)
    if task not in tasks:
        raise ValueError("Unknown local task")
    page = Path(__file__).with_suffix(".html").read_bytes()
    renderers = {f"/{name}.js": Path(__file__).parent / name / "renderer.js"
                 for name in ("twod", "threed")}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json", status=200, state_hash=None, actor_hash=None):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            if state_hash:
                self.send_header("X-PlayGrad-State", state_hash)
            if actor_hash:
                self.send_header("X-PlayGrad-Actor", actor_hash)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            # Avoid flooding the console during animated rollouts.
            if args[1] != "200":
                super().log_message(fmt, *args)

        def do_GET(self):
            path = urlsplit(self.path)
            selected = parse_qs(path.query).get("task", [task])[0]
            if selected not in tasks:
                return self.send_error(400, "Unknown local task")
            if path.path == "/":
                self.send(page, "text/html")
            elif path.path in PUBLICATIONS:
                file = PUBLICATIONS[path.path]
                if not file.is_file() or file.absolute() != file.resolve():
                    return self.send_error(404)
                self.send(file.read_bytes(), "text/html" if file.suffix==".html" else "application/json")
            elif path.path in renderers and renderers[path.path].is_file():
                self.send(renderers[path.path].read_bytes(), "text/javascript")
            elif path.path == "/task":
                scene = None
                if selected == runtime.THRUST or selected in levels:
                    try:
                        sim = runtime.level(selected)
                    except (ValueError, ImportError, RuntimeError, OSError) as exc:
                        return self.send(json.dumps({"error": str(exc), "levels": levels}).encode(), status=422)
                    data = sim.scene["env_state"]
                    scene = {name: data[name] for name in ("polygon", "circle", "thruster", "joint")}
                    scene.update(moving=[b["id"] for b in sim.moving],
                                 limitations=getattr(sim, "limitations", []))
                try:
                    choices = policies(selected)
                except (OSError, ValueError, KeyError) as exc:
                    return self.send(json.dumps({"error": str(exc), "levels": levels}).encode(), status=422)
                self.send(json.dumps(dict(task=selected, scene=scene, pilot=bool(choices), choices=choices,
                                          levels=levels, games=list(runtime.PLAYER_GAMES))).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            archive = self.path in ("/archive", "/restore")
            if not archive and self.path not in ("/reset", "/step", "/agent", "/compare", "/camera", "/reference"):
                return self.send_error(404)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                # A complete branchable snapshot can contain a long circuit or 3D map.
                if not 0 < length <= (12 if archive else 1) * 1024 * 1024:
                    return self.send_error(413)
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object")
                selected = data.get("task", task)
                if selected not in tasks:
                    raise ValueError("Unknown local task")
                state_hash = actor_hash = None
                if archive:
                    from .branch_archive import pack, unpack
                    if self.path == "/archive":
                        blob, summary = pack(data)
                        state = {"zip": base64.b64encode(blob).decode("ascii"), "summary": summary}
                    else:
                        blob = base64.b64decode(data["zip"], validate=True)
                        summary, tree = unpack(blob, task=selected, backend=data.get("backend"))
                        state = {"session": tree, "summary": summary}
                elif self.path == "/reset":
                    seed = data["seed"]
                    if type(seed) is not int or not 0 <= seed < 2**32:
                        raise ValueError("Seed must be an unsigned 32-bit integer")
                    state = runtime.reset(selected, seed, backend=data.get("backend"))
                elif self.path == "/camera":
                    state = camera_frame(selected, data["state"], data["downscale"])
                elif self.path == "/reference":
                    from .viewer_transfer import recording
                    state = recording(selected, data["policy"])
                elif self.path == "/compare":
                    from .compare import comparison
                    state = comparison(selected, data["state"], data["action"], data.get("alternative"))
                elif self.path == "/agent":
                    choices = policies(selected)
                    key = data.get("policy") or next(iter(choices), None)
                    if key not in choices:
                        raise ValueError("No such saved pilot for this task")
                    if key == "rgb":
                        state = {"action": rgb_action(data)}
                    else:
                        from playgrad.agent import action
                        state = {"action": action(selected, data["state"], key)}
                else:
                    state = runtime.step(selected, data["state"], data["action"])
                if self.path in ("/reset", "/step"):
                    from .branch_archive import state_hash as fingerprint
                    state_hash = fingerprint(state)
                elif self.path in ("/agent", "/reference"):
                    from .branch_archive import actor_hash as fingerprint
                    actor_hash = fingerprint(selected, key if self.path == "/agent" else data["policy"])
                body = json.dumps(state, allow_nan=False).encode()
            except (KeyError, ValueError, TypeError, IndexError, ArithmeticError, AttributeError) as exc:
                return self.send(json.dumps({"error": str(exc)}).encode(), status=400)
            except (OSError, RuntimeError, ImportError) as exc:
                return self.send(json.dumps({"error": str(exc)}).encode(), status=503)
            self.send(body, state_hash=state_hash, actor_hash=actor_hash)

    return ThreadingHTTPServer((host, port), Handler)


def serve(task):
    with server(task) as http:
        print(f"PlayGrad · {task} · http://127.0.0.1:8080/", flush=True)
        http.serve_forever()
