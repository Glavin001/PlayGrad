"""Portable single-decision physics batches for the independent native policy oracle."""
import numpy as np

META = ("name", "backend")


def _poses(level, q, v):
    q, v = np.asarray(q, np.float32), np.asarray(v, np.float32)
    if q.shape != v.shape or q.shape[-1] != level.model.nv:
        raise ValueError("Pose and velocity dimensions differ from the model")
    initial = np.float32([[*b["position"], b["rotation"], *b["velocity"], b["angular_velocity"]]
                          for b in level.bodies])
    shape = q.shape[:-1] + (len(level.moving), 3)
    poses = np.broadcast_to(initial, q.shape[:-1] + initial.shape).copy()
    poses[..., list(level.slots), :] = np.concatenate((q.reshape(shape), v.reshape(shape)), axis=-1)
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite pose on tape")
    return poses


def _pack(level, name, backend, start, action, q, v, mask, previous):
    count, skip = mask.shape[:2]
    poses = _poses(level, q, v)
    before = _poses(level, start.q, start.v)
    if level.score_pairs:
        from .overlaps import touching
        incoming = np.concatenate((np.asarray(start.q)[:,None,:], np.asarray(q)[:,:-1]), axis=1)
        for i,j,_ in level.score_pairs:
            hit = touching(level, incoming, i, j)
            mask[:,:,i,j] = mask[:,:,j,i] = hit
    if (count < 1 or skip != level.fixed["frame_skip"] or poses.shape[:2] != (count, skip)
            or before.shape != poses[:, 0].shape):
        raise ValueError("Expected one complete frame-skip window per decision")
    action = np.asarray(action, np.float32)
    if action.shape != (count, 6) or not np.isfinite(action).all():
        raise ValueError("Expected a finite six-input command per decision")
    step, distance = np.asarray(start.step, np.int32), np.asarray(start.distance, np.float32)
    if (step.shape != (count,) or distance.shape != (count,) or not np.isfinite(distance).all()
            or np.any(step < 0) or np.any(step >= level.params["max_timesteps"])):
        raise ValueError("Invalid decision boundary")
    prev = np.zeros_like(mask[:, 0]) if previous is None else np.asarray(previous, bool)
    if prev.shape != mask[:, 0].shape or not np.array_equal(prev, prev.swapaxes(1, 2)):
        raise ValueError("Expected symmetric input contacts")
    return dict(name=np.array(name or level.level_id), backend=np.array(backend),
                before=before, poses=poses, active_pairs=mask, previous=prev,
                previous_known=(step == 0) | (previous is not None),
                action=action, discrete=np.full(count, -1, np.int32),
                multi=np.full((count, 6), -1, np.int32), step=step, distance=distance)


def from_cpu(level, state, action, *, previous=None):
    """Return (normal next state, one-row tape) from a single Level.step call."""
    from types import SimpleNamespace
    from playgrad.runtime import bindings

    frames = []
    command = bindings(action)
    nxt = level.step(state, command, on_substep=lambda *frame: frames.append(frame))
    q, v, contacts = zip(*frames, strict=True)
    n = len(level.bodies)
    active = np.zeros((1, len(frames), n, n), bool)
    for i, pairs in enumerate(contacts):
        for a, b in pairs:
            active[0, i, a, b] = active[0, i, b, a] = True
    start = SimpleNamespace(**{key: [state[key]] for key in ("q", "v", "step", "distance")})
    tape = _pack(level, None, "mujoco_cpu", start, [command], [q], [v], active, previous)
    if type(action) is int:
        tape["discrete"][0] = action
    elif isinstance(action, dict):
        tape["multi"][0] = action["multi_discrete"]
    return nxt, tape


def from_gpu(level, state, action, q, v, pair, dist, *, name=None, previous=None):
    """Pack a device_get of a batch. q/v and decoded pair/dist are [batch, skip, width]."""
    pair, dist = np.asarray(pair), np.asarray(dist)
    model = level.model
    if (pair.ndim != 3 or pair.shape != dist.shape or not np.issubdtype(pair.dtype, np.integer)
            or np.any(pair < -1) or np.any(pair >= model.npair)
            or not np.isfinite(dist[pair >= 0]).all()):
        raise ValueError("Invalid decoded contact table")
    n = len(level.bodies)
    active = np.zeros((*pair.shape[:2], n, n), bool)
    rows, frames, slots = np.nonzero((pair >= 0) & (dist <= 0))
    ids = pair[rows, frames, slots]
    shapes = np.asarray(level.shape_ids)
    a, b = shapes[model.pair_geom1[ids]], shapes[model.pair_geom2[ids]]
    active[rows, frames, a, b] = active[rows, frames, b, a] = True
    return _pack(level, name, "nabla_cuda", state, action, q, v, active, previous)


def concatenate(tapes):
    """Stack decisions from one model. Rows may be independent or from successive times."""
    first, *rest = tapes
    if any(first[k] != t[k] for t in rest for k in META):
        raise ValueError("Mixed level or backend")
    return {k: first[k] if k in META else np.concatenate([t[k] for t in [first, *rest]])
            for k in first}
