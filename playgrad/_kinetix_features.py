"""Kinetix forward observations, MIT license, see notices/Kinetix.txt.
Copyright 2024 Michael Matthews. Extracted at 80ee9c292837c825cafaf9889323fdcc212efd1b.
Regenerate with scripts/symbolic_vendor.py. Type hints are postponed, and the
result is a NamedTuple. No simulator, environment wrapper or inverse renderer.
"""
from __future__ import annotations
from typing import Callable, NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

from .observations import get_pairwise_interaction_indices


def _get_base_shape_features(
    density: jnp.ndarray, roles: jnp.ndarray, shapes: RigidBody, env_params: EnvParams
) -> jnp.ndarray:
    cos = jnp.cos(shapes.rotation)
    sin = jnp.sin(shapes.rotation)
    return jnp.concatenate(
        [
            shapes.position,
            shapes.velocity,
            jnp.expand_dims(shapes.inverse_mass, axis=1),
            jnp.expand_dims(shapes.inverse_inertia, axis=1),
            jnp.expand_dims(density, axis=1),
            jnp.expand_dims(jnp.tanh(shapes.angular_velocity / 10), axis=1),
            jax.nn.one_hot(roles, env_params.num_shape_roles),
            jnp.expand_dims(sin, axis=1),
            jnp.expand_dims(cos, axis=1),
            jnp.expand_dims(shapes.friction, axis=1),
            jnp.expand_dims(shapes.restitution, axis=1),
        ],
        axis=1,
    )


def add_circle_features(
    base_features: jnp.ndarray, shapes: RigidBody, env_params: EnvParams, static_env_params: StaticEnvParams
):
    return jnp.concatenate(
        [
            base_features,
            shapes.radius[:, None],
            jnp.ones_like(base_features[:, :1]),  # one for circle
        ],
        axis=1,
    )


def make_circle_features(
    state: EnvState, env_params: EnvParams, static_env_params: StaticEnvParams
) -> tuple[jnp.ndarray, jnp.ndarray]:
    base_features = _get_base_shape_features(state.circle_densities, state.circle_shape_roles, state.circle, env_params)
    node_features = add_circle_features(base_features, state.circle, env_params, static_env_params)
    return node_features, state.circle.active


def add_polygon_features(
    base_features: jnp.ndarray, shapes: RigidBody, env_params: EnvParams, static_env_params: StaticEnvParams
):
    vertices = jnp.where(
        jnp.arange(static_env_params.max_polygon_vertices)[None, :, None] < shapes.n_vertices[:, None, None],
        shapes.vertices,
        jnp.zeros_like(shapes.vertices) - 1,
    )

    return jnp.concatenate(
        [
            base_features,
            jnp.zeros_like(base_features[:, :1]),  # zero for polygon
            vertices.reshape((vertices.shape[0], -1)),
            jnp.expand_dims((shapes.n_vertices <= 3), axis=1),
        ],
        axis=1,
    )


def make_polygon_features(
    state: EnvState, env_params: EnvParams, static_env_params: StaticEnvParams
) -> tuple[jnp.ndarray, jnp.ndarray]:
    base_features = _get_base_shape_features(
        state.polygon_densities, state.polygon_shape_roles, state.polygon, env_params
    )
    node_features = add_polygon_features(base_features, state.polygon, env_params, static_env_params)
    return node_features, state.polygon.active


def make_unified_shape_features(
    state: EnvState, env_params: EnvParams, static_env_params: StaticEnvParams
) -> tuple[jnp.ndarray, jnp.ndarray]:
    base_p = _get_base_shape_features(state.polygon_densities, state.polygon_shape_roles, state.polygon, env_params)
    base_c = _get_base_shape_features(state.circle_densities, state.circle_shape_roles, state.circle, env_params)
    base_p = add_polygon_features(base_p, state.polygon, env_params, static_env_params)
    base_p = add_circle_features(base_p, state.polygon, env_params, static_env_params)

    base_c = add_polygon_features(base_c, state.circle, env_params, static_env_params)
    base_c = add_circle_features(base_c, state.circle, env_params, static_env_params)

    return jnp.concatenate([base_p, base_c], axis=0), jnp.concatenate(
        [state.polygon.active, state.circle.active], axis=0
    )


def make_joint_features(
    state: EnvState, env_params: EnvParams, static_env_params: StaticEnvParams
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    # Returns joint_features, indexes, mask, of shape:
    # (2 * J, K), (2 * J, 2), (2 * J,)
    def _create_joint_features(joints):
        # 2, J, A
        J = joints.active.shape[0]

        def _create_1way_joint_features(direction):
            from_pos = jax.lax.select(direction, joints.a_relative_pos, joints.b_relative_pos)
            to_pos = jax.lax.select(direction, joints.b_relative_pos, joints.a_relative_pos)

            rotation_sin, rotation_cos = jnp.sin(joints.rotation), jnp.cos(joints.rotation)
            rotation_max_sin = jnp.sin(joints.max_rotation) * joints.motor_has_joint_limits
            rotation_max_cos = jnp.cos(joints.max_rotation) * joints.motor_has_joint_limits
            rotation_min_sin = jnp.sin(joints.min_rotation) * joints.motor_has_joint_limits
            rotation_min_cos = jnp.cos(joints.min_rotation) * joints.motor_has_joint_limits

            rotation_diff_max = (joints.max_rotation - joints.rotation) * joints.motor_has_joint_limits
            rotation_diff_min = (joints.min_rotation - joints.rotation) * joints.motor_has_joint_limits

            base_features = jnp.concatenate(
                [
                    (joints.active * 1.0)[:, None],
                    (joints.is_fixed_joint * 1.0)[:, None],  # J, 1
                    from_pos,
                    to_pos,
                    rotation_sin[:, None],
                    rotation_cos[:, None],
                ],
                axis=1,
            )
            rjoint_features = (
                jnp.concatenate(
                    [
                        joints.motor_speed[:, None],
                        joints.motor_power[:, None],
                        (joints.motor_on * 1.0)[:, None],
                        (joints.motor_has_joint_limits * 1.0)[:, None],
                        jax.nn.one_hot(state.motor_bindings, num_classes=static_env_params.num_motor_bindings),
                        rotation_min_sin[:, None],
                        rotation_min_cos[:, None],
                        rotation_max_sin[:, None],
                        rotation_max_cos[:, None],
                        rotation_diff_min[:, None],
                        rotation_diff_max[:, None],
                    ],
                    axis=1,
                )
                * (1.0 - (joints.is_fixed_joint * 1.0))[:, None]
            )

            return jnp.concatenate([base_features, rjoint_features], axis=1)

        # 2, J, A
        joint_features = jax.vmap(_create_1way_joint_features)(jnp.array([False, True]))

        # J, 2
        indexes_from = jnp.concatenate([joints.b_index[:, None], joints.a_index[:, None]], axis=1)
        indexes_to = jnp.concatenate([joints.a_index[:, None], joints.b_index[:, None]], axis=1)

        indexes_from = jnp.where(joints.active[:, None], indexes_from, jnp.zeros_like(indexes_from))
        indexes_to = jnp.where(joints.active[:, None], indexes_to, jnp.zeros_like(indexes_to))

        indexes = jnp.concatenate([indexes_from, indexes_to], axis=0)
        mask = jnp.concatenate([joints.active, joints.active], axis=0)

        return joint_features.reshape((2 * J, -1)), indexes, mask

    return _create_joint_features(state.joint)


def make_thruster_features(
    state: EnvState, env_params: EnvParams, static_env_params: StaticEnvParams
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    # Returns thruster_features, indexes, mask, of shape:
    # (T, K), (T,), (T,)
    def _create_thruster_features(thrusters):
        cos = jnp.cos(thrusters.rotation)
        sin = jnp.sin(thrusters.rotation)
        return jnp.concatenate(
            [
                (thrusters.active * 1.0)[:, None],
                (thrusters.relative_position),
                jax.nn.one_hot(state.thruster_bindings, num_classes=static_env_params.num_thruster_bindings),
                sin[:, None],
                cos[:, None],
                thrusters.power[:, None],
            ],
            axis=1,
        )

    return _create_thruster_features(state.thruster), state.thruster.object_index, state.thruster.active


def _get_symbolic_features(state: EnvState, env_params: EnvParams, static_env_params: StaticEnvParams):
    nshapes = static_env_params.num_polygons + static_env_params.num_circles

    polygon_features, polygon_mask = make_polygon_features(state, env_params, static_env_params)
    mask_to_ignore_walls_ceiling = np.ones(static_env_params.num_polygons, dtype=bool)
    mask_to_ignore_walls_ceiling[np.array([i for i in range(1, static_env_params.num_static_fixated_polys)])] = False

    polygon_features = polygon_features[mask_to_ignore_walls_ceiling]
    polygon_mask = polygon_mask[mask_to_ignore_walls_ceiling]

    circle_features, circle_mask = make_circle_features(state, env_params, static_env_params)
    joint_features, joint_idxs, joint_mask = make_joint_features(state, env_params, static_env_params)
    thruster_features, thruster_idxs, thruster_mask = make_thruster_features(state, env_params, static_env_params)

    two_J = joint_features.shape[0]
    J = two_J // 2  # for symbolic only have the one
    joint_features = jnp.concatenate(
        [
            joint_features[:J],  # shape (2 * J, K)
            (jax.nn.one_hot(joint_idxs[:J, 0], nshapes)),  # shape (2 * J, N)
            (jax.nn.one_hot(joint_idxs[:J, 1], nshapes)),  # shape (2 * J, N)
        ],
        axis=1,
    )
    thruster_features = jnp.concatenate(
        [
            thruster_features,
            (jax.nn.one_hot(thruster_idxs, nshapes)),
        ],
        axis=1,
    )

    polygon_features = jnp.where(polygon_mask[:, None], polygon_features, 0.0)
    circle_features = jnp.where(circle_mask[:, None], circle_features, 0.0)
    joint_features = jnp.where(joint_mask[:J, None], joint_features, 0.0)
    thruster_features = jnp.where(thruster_mask[:, None], thruster_features, 0.0)

    return nshapes, polygon_features, circle_features, joint_features, thruster_features, joint_idxs, thruster_idxs


def make_render_symbolic(
    env_params: EnvParams, static_env_params: StaticEnvParams, padded: bool = False, clip: bool = True
) -> Callable[[EnvState], jnp.ndarray]:
    def render_symbolic(state: EnvState) -> jnp.ndarray:
        _, polygon_features, circle_features, joint_features, thruster_features, _, _ = _get_symbolic_features(
            state, env_params, static_env_params
        )
        if padded:
            # pad final dimension with zeros to make all length max_width
            max_width = max(
                polygon_features.shape[-1],
                circle_features.shape[-1],
                joint_features.shape[-1],
                thruster_features.shape[-1],
            )
            polygon_features = jnp.pad(
                polygon_features, ((0, 0), (0, max_width - polygon_features.shape[-1]))
            )  # (2, 36)
            circle_features = jnp.pad(circle_features, ((0, 0), (0, max_width - circle_features.shape[-1])))  # (2, 36)
            joint_features = jnp.pad(joint_features, ((0, 0), (0, max_width - joint_features.shape[-1])))  # (1, 36)
            thruster_features = jnp.pad(
                thruster_features, ((0, 0), (0, max_width - thruster_features.shape[-1]))
            )  # (1, 36)
            # stack
            obs = jnp.concatenate(
                [polygon_features, circle_features, joint_features, thruster_features], axis=0
            )  # (6, 36)
            # add one-hot encoding of the shape type (+4 to feature dim)
            n_polys, n_circles, n_joints, n_thrusters = (
                polygon_features.shape[0],
                circle_features.shape[0],
                joint_features.shape[0],
                thruster_features.shape[0],
            )
            object_types = jnp.array([0] * n_polys + [1] * n_circles + [2] * n_joints + [3] * n_thrusters)  # (6,)
            one_hot_object_types = jax.nn.one_hot(object_types, 4)  # (6, 4)
            obs = jnp.concatenate([obs, one_hot_object_types], axis=-1)  # (6, 40)
            # add gravity (+1 to feature dim)
            gravity = jnp.full((obs.shape[0], 1), state.gravity[1] / 10)  # (6, 1)
            obs = jnp.concatenate([obs, gravity], axis=-1)  # (6, 41)
            # clip
            if clip:
                obs = jnp.clip(obs, min=-10.0, max=10.0)
            obs = jnp.nan_to_num(obs)
            return obs

        else:
            obs = jnp.concatenate(
                [
                    polygon_features.flatten(),
                    circle_features.flatten(),
                    joint_features.flatten(),
                    thruster_features.flatten(),
                    jnp.array([state.gravity[1]]) / 10,
                ],
                axis=0,
            )
            if clip:
                obs = jnp.clip(obs, min=-10.0, max=10.0)
            obs = jnp.nan_to_num(obs)
            return obs

    return render_symbolic


class EntityObservation(NamedTuple):
    circles: jnp.ndarray
    polygons: jnp.ndarray
    joints: jnp.ndarray
    thrusters: jnp.ndarray

    circle_mask: jnp.ndarray
    polygon_mask: jnp.ndarray
    joint_mask: jnp.ndarray
    thruster_mask: jnp.ndarray
    attention_mask: jnp.ndarray
    # collision_mask: jnp.ndarray

    joint_indexes: jnp.ndarray
    thruster_indexes: jnp.ndarray


def make_render_entities(env_params, static_params, ignore_attention_mask=False):
    _, _, _, circle_circle_pairs, circle_rect_pairs, rect_rect_pairs = get_pairwise_interaction_indices(static_params)
    circle_rect_pairs = circle_rect_pairs.at[:, 0].add(static_params.num_polygons)
    circle_circle_pairs = circle_circle_pairs + static_params.num_polygons

    def render_entities(state: EnvState):
        state = jax.tree.map(lambda x: jnp.nan_to_num(x), state)

        joint_features, joint_indexes, joint_mask = make_joint_features(state, env_params, static_params)
        thruster_features, thruster_indexes, thruster_mask = make_thruster_features(state, env_params, static_params)

        poly_nodes, poly_mask = make_polygon_features(state, env_params, static_params)
        circle_nodes, circle_mask = make_circle_features(state, env_params, static_params)

        def _add_grav(nodes):
            return jnp.concatenate(
                [nodes, jnp.zeros((nodes.shape[0], 1)) + state.gravity[1] / 10], axis=-1
            )  # add gravity to each shape's embedding

        poly_nodes = _add_grav(poly_nodes)
        circle_nodes = _add_grav(circle_nodes)

        # Shape of something like (NPoly + NCircle + 2 * NJoint + NThruster )
        mask_flat_shapes = jnp.concatenate([poly_mask, circle_mask], axis=0)
        num_shapes = static_params.num_polygons + static_params.num_circles

        def make_n_squared_mask(val):
            # val has shape N of bools.
            N = val.shape[0]
            A = jnp.eye(N, N, dtype=bool)  # also have things attend to themselves
            # Make the shapes fully connected
            full_mask = A.at[:num_shapes, :num_shapes].set(jnp.ones((num_shapes, num_shapes), dtype=bool))

            one_hop_connected = jnp.zeros((N, N), dtype=bool)
            one_hop_connected = one_hop_connected.at[joint_indexes[:, 0], joint_indexes[:, 1]].set(True)
            one_hop_connected = one_hop_connected.at[0, 0].set(False)  # invalid joints have indices of (0, 0)

            multi_hop_connected = jnp.logical_not(state.collision_matrix)

            collision_mask = state.collision_matrix

            # where val is false, we want to mask out the row and column.
            full_mask = full_mask & (val[:, None]) & (val[None, :])
            collision_mask = collision_mask & (val[:, None]) & (val[None, :])
            multi_hop_connected = multi_hop_connected & (val[:, None]) & (val[None, :])
            one_hop_connected = one_hop_connected & (val[:, None]) & (val[None, :])
            collision_manifold_mask = jnp.zeros_like(collision_mask)

            def _set(collision_manifold_mask, pairs, active):
                return collision_manifold_mask.at[
                    pairs[:, 0],
                    pairs[:, 1],
                ].set(active)

            collision_manifold_mask = _set(
                collision_manifold_mask,
                rect_rect_pairs,
                jnp.logical_or(state.acc_rr_manifolds.active[..., 0], state.acc_rr_manifolds.active[..., 1]),
            )

            collision_manifold_mask = _set(collision_manifold_mask, circle_rect_pairs, state.acc_cr_manifolds.active)
            collision_manifold_mask = _set(collision_manifold_mask, circle_circle_pairs, state.acc_cc_manifolds.active)
            collision_manifold_mask = collision_manifold_mask & (val[:, None]) & (val[None, :])

            return jnp.concatenate(
                [full_mask[None], multi_hop_connected[None], one_hop_connected[None], collision_manifold_mask[None]],
                axis=0,
            )

        if ignore_attention_mask:
            mask_n_squared = None
        else:
            mask_n_squared = make_n_squared_mask(mask_flat_shapes)
        return EntityObservation(
            circles=circle_nodes,
            polygons=poly_nodes,
            joints=joint_features,
            thrusters=thruster_features,
            circle_mask=circle_mask,
            polygon_mask=poly_mask,
            joint_mask=joint_mask,
            thruster_mask=thruster_mask,
            attention_mask=mask_n_squared,
            joint_indexes=joint_indexes,
            thruster_indexes=thruster_indexes,
        )

    return render_entities
