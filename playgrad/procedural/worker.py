"""Isolated online proposal generator. Uses locked JAX 0.9 and Jax2D, never Kinetix."""
import dataclasses
from functools import cache
import json
import sys

import jax
import jax.numpy as jnp

from .vendor import mutators as m, ued
from .vendor.utils import permute_state


# Extra per-entity fields in Kinetix's portable scene format.
EXTRA = {
    entity: {"role": entity+"_shape_roles", "highlighted": entity+"_highlighted",
             "density": entity+"_densities"} for entity in ("polygon", "circle")
}
EXTRA.update(joint=dict(motor_binding="motor_bindings", motor_auto="motor_auto"),
             thruster=dict(thruster_binding="thruster_bindings"))


def canonical_ids(fixed, scene=None):
    """Keep stable names distinct from slots that shift on padding or permutation."""
    # A user-supplied ID can equal another kind's default ID or the name of
    # a future padding slot. Reserve *all* names before any new allocation.
    taken = set()
    slots = {}
    for name in EXTRA:
        capacity = getattr(fixed, "num_" + name + "s")
        labels = [None] * capacity
        if scene:
            for i, item in enumerate(scene["env_state"][name]):
                if "canonical_id" in item:
                    label = item["canonical_id"]
                    if not isinstance(label, str) or not label or label in taken:
                        raise ValueError(f"Duplicate or invalid canonical_id {label!r}")
                    taken.add(label)
                    labels[i] = label
        slots[name] = labels
    for name, labels in slots.items():
        for i, existing in enumerate(labels):
            if existing is not None:
                continue
            stem = f"{name}/{i}"
            candidate = stem
            suffix = 0
            while candidate in taken:
                suffix += 1
                candidate = f"{stem}#{suffix}"
            taken.add(candidate)
            labels[i] = candidate
    return slots


def permute_ids(ids, key, fixed):
    # Same four subkeys and locked wall prefix as vendor.utils.permute_state.
    for kind, sub in zip(("circle", "polygon", "joint", "thruster"),
                         jax.random.split(key, 5)[1:], strict=True):
        start = fixed.num_static_fixated_polys if kind == "polygon" else 0
        order = jax.random.permutation(sub, jnp.arange(start, len(ids[kind])), independent=True)
        ids[kind][start:] = [ids[kind][i] for i in order.tolist()]


def pack(state, params, fixed, ids=None):
    state = jax.device_get(state)
    ids = ids or canonical_ids(fixed)
    data = dict(gravity=state.gravity.tolist(), collision_matrix=state.collision_matrix.tolist())
    for entity, extra in EXTRA.items():
        block = getattr(state, entity)
        arrays = {f.name: getattr(block, f.name) for f in dataclasses.fields(block)}
        arrays.update({name: getattr(state, attr) for name, attr in extra.items()})
        data[entity] = [dict(canonical_id=ids[entity][i], **{k: value[i].tolist() for k, value in arrays.items()})
                        for i in range(len(block.active))]
    for idx, item in enumerate(data["polygon"] + data["circle"]):
        item["id"] = idx
    return dict(version=1, env_params=dataclasses.asdict(params),
                static_env_params=dataclasses.asdict(fixed), env_state=data)


def unpack(scene):
    settings = dict(scene["static_env_params"])
    settings["screen_dim"] = tuple(settings["screen_dim"])
    fixed = ued.StaticEnvParams(**settings)
    params = ued.EnvParams(**scene["env_params"])
    state = ued.create_empty_env(fixed)
    data = scene["env_state"]
    changes = dict(gravity=jnp.asarray(data["gravity"], dtype=state.gravity.dtype))
    for entity, extra in EXTRA.items():
        block = getattr(state, entity)
        rows = data[entity]
        if len(rows) != len(block.active):
            raise ValueError(f"{entity} capacity differs from static settings")

        def column(name, template):
            return jnp.asarray([r[name] if name not in ("highlighted", "motor_auto") else r.get(name, False)
                                for r in rows], dtype=template.dtype).reshape(template.shape)
        changes[entity] = block.replace(**{
            f.name: column(f.name, getattr(block, f.name)) for f in dataclasses.fields(block)})
        for name, attr in extra.items():
            changes[attr] = column(name, getattr(state, attr))
    return ued.expand_env_state(state.replace(**changes), fixed), params, fixed


@cache
def sampler(size):
    p = ued.EnvParams()
    if size == "locomotion":
        fixed = ued.StaticEnvParams(num_polygons=10, num_circles=2, num_joints=6,
                                    num_thrusters=1, frame_skip=2)
        return p, fixed, ued.make_reset_fn_custom_distribution(size, p, fixed)
    fixed = ued.static_env_params_from_size(size)
    return p, fixed, ued.make_reset_fn_sample_kinetix_level(p, fixed)


@cache
def mutations(p, fixed):
    cfg = ued.UEDParams()
    random = ued.make_mutate_env(fixed, p, cfg)
    return dict(add=m.mutate_add_shape, attach=m.mutate_add_connected_shape_proper,
                remove=m.mutate_remove_shape, remove_joint=m.mutate_remove_joint,
                role=m.mutate_swap_role, fixture=m.mutate_toggle_fixture,
                add_thruster=m.mutate_add_thruster, remove_thruster=m.mutate_remove_thruster,
                gravity=m.mutate_change_gravity, position=m.mutate_change_shape_location,
                size=m.make_mutate_change_shape_size(p, fixed),
                rotation=m.make_mutate_change_shape_rotation(p, fixed),
                permute=lambda k, s, *_: permute_state(k, s, fixed),
                random=lambda k, s, *_: random(k, s))


@cache
def operation_fn(p, fixed, operation):
    """Compile each operation once per layout even for long mutation batches."""
    fn = mutations(p, fixed)[operation]
    cfg = ued.UEDParams()
    return jax.jit(lambda key, state: fn(key, state, p, fixed, cfg))


def generate(key, mode, size, scenes, operations):
    source = None
    if mode == "list":
        index = int(jax.random.randint(jax.random.split(key)[1], (), 0, len(scenes)))
        source = index
        state, p, fixed = unpack(scenes[index])
        if size or len(scenes) > 1:
            required = {"num_"+kind+"s": max(len(s["env_state"][kind]) for s in scenes)
                        for kind in EXTRA}
            fixed = ued.static_env_params_from_size(size) if size else fixed.replace(**required)
            if any(getattr(fixed, name) < count for name, count in required.items()):
                raise ValueError("Target size too small for the list")
            state = ued.expand_env_state(state, fixed)
    elif mode in ("empty", "dummy"):
        fixed = ued.static_env_params_from_size(size)
        p, state = ued.EnvParams(), ued.create_empty_env(fixed)
    else:
        sample_key = key
        if mode == "random_all":
            sample_key, branch = jax.random.split(key)
            size = "sml"[int(jax.random.randint(branch, (), 0, 3))]
        elif mode == "locomotion":
            size = mode
        elif mode != "random":
            raise ValueError(mode)
        source = size
        p, fixed, sample = sampler(size)
        state = sample(sample_key)
        if mode == "random_all":
            fixed = ued.static_env_params_from_size("l")
            state = ued.expand_env_state(state, fixed)
    ids = canonical_ids(fixed, scenes[source] if mode == "list" else None)
    if mode == "list" and scenes[source].get("_permute_list"):
        # The suffix value is ignored upstream. List order determines the subkey.
        sub = jax.random.split(jax.random.PRNGKey(0), len(scenes))[source]
        permute_ids(ids, sub, fixed)
        state = permute_state(sub, state, fixed)
    for i, operation in enumerate(operations):
        sub = jax.random.fold_in(key, i)
        if operation == "permute":
            permute_ids(ids, sub, fixed)
        state = operation_fn(p, fixed, operation)(sub, state)
    return dict(key=key.tolist(), source=source, scene=pack(state, p, fixed, ids))


def batch(request):
    root = jax.random.PRNGKey(request["seed"])
    count = request["count"]
    if request["filter_steps"]:
        count *= request["ratio"]
        root, sub = jax.random.split(root)
        keys = jax.random.split(sub, count)
        root, reset = jax.random.split(root)
        reset_keys = jax.random.split(reset, count)
        root, _ = jax.random.split(root)  # no-op stepping keys
        _, choice = jax.random.split(root)
    elif request.get("split_root", False):
        # Kinetix create_vmapped_filtered_distribution without the filter.
        choice, sub = jax.random.split(root)
        reset_keys = keys = jax.random.split(sub, count)
    else:
        reset_keys = keys = [jax.random.PRNGKey(s) for s in request["seeds"]]
        choice = root
    return dict(choice_key=choice.tolist(), level_rngs=jnp.stack(reset_keys).tolist(), candidates=[
        generate(k, request["mode"], request["size"], request["scenes"], request["mutations"])
        for k in keys])


if __name__ == "__main__":
    json.dump(batch(json.load(sys.stdin)), sys.stdout, allow_nan=False)
