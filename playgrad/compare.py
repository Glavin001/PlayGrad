"""Compare two controls from the same immutable decision boundary in the inspector."""
import math

from . import runtime
from .player_gradients import CAMERAS, CURSORS

SCALES = (0.01, 0.003, 0.001)


def idle(task):
    if task.startswith("kinetix/"):
        return [0.]*6
    if task in (runtime.AIM, runtime.AIM2D):
        return [0.,0.,0]
    if task == runtime.CRAFT:
        return {"kind":"wait"}
    return {"duration_ms":200, "key_hold":[]}


def _roll(task, state, action):
    """Change only the first decision. Both continuations then wait."""
    sim = runtime.physical_level(task, state) if task.startswith('kinetix/') else None
    signature = []
    events = []
    counters = ("hits", "shots", "completed", "invalid", "respawns", "damage",
                "damage_taken", "collisions", "missed", "lap")
    total = 0.
    for t in range(4):
        before = state
        contacts = []
        control = action if not t else idle(task)
        if task.startswith("kinetix/"):
            def record(q, v, pairs):
                contacts.append(sorted(tuple(sorted(pair)) for pair in pairs))
            state = sim.step(state, runtime.bindings(control), on_substep=record)
        else:
            state = runtime.step(task, state, control)
        total += state["reward"]
        signature.append((contacts, tuple(state.get(k) for k in (
            "event", "reason", "terminated", "truncated", *counters))))
        for name in counters:
            if (name in before and isinstance(state.get(name), (int, float))
                    and state[name] != before[name]):
                events.append(f"{t+1} · {name.replace('_', ' ')} {state[name]-before[name]:+g}")
        if state["terminated"] or state["truncated"]:
            break
    event = {1:"goal", -1:"hazard"}.get(state.get("event"))
    if event is None:
        event = state.get("reason") or ("terminal" if state["terminated"] else
                                       "timeout" if state["truncated"] else "window end")
    summary = dict(steps=t+1, reward=float(total), outcome=event, events=events)
    return state, signature, summary


def _sensitivity(task, state, action, signature):
    """Centered differences stop at mode changes, clamps and unsupported controls."""
    from .families import inputs
    sim = runtime.physical_level(task, state)
    slopes = []
    for binding in inputs(sim)[0]:
        low = -1 if binding < 4 else 0
        previous = None
        record = dict(control=("Motor "+str(binding+1) if binding<4 else "Thrust "+str(binding-3)),
                      status="clamp boundary")
        for h in SCALES:
            if not low+h < action[binding] < 1-h:
                continue
            results = []
            for sign in (1,-1):
                cmd = list(action)
                cmd[binding] += sign*h
                results.append(_roll(task, state, cmd))
            if any(row[1]!=signature for row in results):
                record["status"]="contact or event change"
                previous = None
                continue
            slope = (results[0][2]["reward"] - results[1][2]["reward"])/(2*h)
            if previous is not None and abs(slope-previous) <= .001+.05*abs(previous):
                record.update(status="stable", derivative=slope, h=h)
                break
            record["status"]="unstable"
            previous = slope
        slopes.append(record)
    return slopes


def _pointer(task, state, action):
    """Read the actual next viewport coordinates. Keep discrete commands fixed."""
    game = task.split("/")[1]
    if task in (runtime.AIM, runtime.AIM2D):
        field = "view" if task==runtime.AIM else "cursor"
        def offset(i, amount):
            command = list(action)
            command[i] += amount
            return command if abs(command[i]) <= 1000 else None
    elif game in CAMERAS or game in CURSORS:
        field = "pointer" if task==runtime.CRAFT else "cursor" if game in CURSORS else None
        if "kind" in action:
            return []
        def offset(i, amount):
            key = ("dx","dy")[i]
            mouse = {"mode":"relative","dx":0,"dy":0,**action.get("mouse",{})}
            mouse[key] += amount
            return dict(action,mouse=mouse) if abs(mouse[key]) <= 1000 else None
    else:
        return []
    def component(s, i):
        return s[field][i] if field else s[("yaw","pitch")[i]]
    angular = field in ("view",None)
    baseline = runtime.step(task,state,action)
    output = []
    for i in (0,1):
        label = ("Yaw","Pitch")[i] if angular else ("Cursor x","Cursor y")[i]
        record = dict(control=label,status="clamp boundary")
        output.append(record)
        a,b = offset(i,-1),offset(i,1)
        if a is None or b is None:
            continue
        left,right = (runtime.step(task,state,cmd) for cmd in (a,b))
        def delta(x,y):
            d=component(x,i)-component(y,i)
            return math.atan2(math.sin(d),math.cos(d)) if angular else d
        lo,hi = delta(baseline,left),delta(right,baseline)
        if abs(lo-hi) <= 1e-5 + .01*abs(lo):
            record.update(status="stable",derivative=500.*(lo+hi),h=.001)
    return output


def comparison(task, state, action, alternative=None):
    if state["terminated"] or state["truncated"]:
        raise ValueError("Choose a frame before the end of the episode")
    if alternative is None:
        alternative = idle(task)
    _, signature, a = _roll(task,state,action)
    _, other, b = _roll(task,state,alternative)
    if task.startswith("kinetix/"):
        slopes = _sensitivity(task,state,runtime.bindings(action),signature)
        other_slopes = _sensitivity(task,state,runtime.bindings(alternative),other)
        target = "Four-step return per unit of the first command"
    else:
        slopes = _pointer(task,state,action)
        other_slopes = _pointer(task,state,alternative)
        target = ("Next camera angle in radians or cursor position in pixels per viewport" if slopes or other_slopes else
                  "Discrete commands only. Compare the observed rewards.")
    first = next((i for i, (x, y) in enumerate(zip(signature, other), 1) if x != y), None)
    return dict(selected=a, comparison=b, delta=a["reward"]-b["reward"], changed=signature!=other,
                slopes=slopes, other_slopes=other_slopes, first_change=first, alternative=alternative,
                measurement=target, method="CPU centered differences")
