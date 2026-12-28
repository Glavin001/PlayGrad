# Kinetix 80ee9c2, MIT. See notices/Kinetix.txt and notices/procedural.md.
from enum import Enum
from functools import partial
from typing import Callable

import chex
import jax
import jax.numpy as jnp
from jax2d.engine import PhysicsEngine

from .env_state import EnvParams, EnvState, StaticEnvParams
from .distributions import (
    sample_kinetix_level,
)
from .mutators import (
    make_mutate_change_shape_rotation,
    make_mutate_change_shape_size,
    mutate_add_connected_shape,
    mutate_add_connected_shape_proper,
    mutate_add_shape,
    mutate_add_thruster,
    mutate_change_gravity,
    mutate_change_shape_location,
    mutate_remove_joint,
    mutate_remove_shape,
    mutate_remove_thruster,
    mutate_swap_role,
    mutate_toggle_fixture,
)
from .locomotion_distribution import make_reset_fn_custom_distribution
from .ued_state import UEDParams
from .utils import create_empty_env, static_env_params_from_size
from .padding import expand_env_state


def make_mutate_env(static_env_params: StaticEnvParams, env_params: EnvParams, ued_params: UEDParams):
    mutate_size = make_mutate_change_shape_size(env_params, static_env_params)
    mutate_rot = make_mutate_change_shape_rotation(env_params, static_env_params)

    def mutate_level(rng, level: EnvState, n=1):
        def inner(carry: tuple[chex.PRNGKey, EnvState], _):
            rng, level = carry
            rng, _rng, _rng2 = jax.random.split(rng, 3)

            any_rects_left = jnp.logical_not(level.polygon.active).sum() > 0
            any_circles_left = jnp.logical_not(level.circle.active).sum() > 0
            any_joints_left = jnp.logical_not(level.joint.active).sum() > 0
            any_thrust_left = jnp.logical_not(level.thruster.active).sum() > 0
            has_any_thursters = level.thruster.active.sum() > 0

            can_do_add_shape = any_rects_left | any_circles_left
            can_do_add_joint = can_do_add_shape & any_joints_left

            all_mutations = [
                mutate_add_shape,
                mutate_add_connected_shape_proper,
                mutate_remove_joint,
                mutate_remove_shape,
                mutate_swap_role,
                mutate_add_thruster,
                mutate_remove_thruster,
                mutate_toggle_fixture,
                mutate_size,
                mutate_change_shape_location,
                mutate_rot,
            ]

            def mypartial(f):
                def inner(rng, level):
                    return f(rng, level, env_params, static_env_params, ued_params)

                return inner

            probs = jnp.array(
                [
                    can_do_add_shape * 1.0,
                    can_do_add_joint * 1.0,
                    0.0,
                    0.0,
                    1.0,
                    any_thrust_left * 1.0,
                    has_any_thursters * 1.0,
                    0.1,
                    1.0,
                    1.0,
                    1.0,
                ]
            )

            all_mutations = [mypartial(i) for i in all_mutations]
            index = jax.random.choice(_rng, jnp.arange(len(all_mutations)), (), p=probs)
            level = jax.lax.switch(index, all_mutations, _rng2, level)

            return (rng, level), None

        (_, level), _ = jax.lax.scan(inner, (rng, level), None, length=n)
        return level

    return mutate_level


def make_reset_fn_sample_kinetix_level(
    env_params: EnvParams,
    static_env_params: StaticEnvParams,
    ued_params: UEDParams = None,
    physics_engine: PhysicsEngine = None,
):

    ued_params = ued_params or UEDParams()
    physics_engine = physics_engine or PhysicsEngine(static_env_params)

    def reset(rng):
        sampled_level = sample_kinetix_level(rng, physics_engine, env_params, static_env_params, ued_params)

        return sampled_level

    return reset


def make_reset_fn_sample_kinetix_level_different_static_env_params(
    env_params: EnvParams,
    static_env_params: StaticEnvParams,
    different_static_env_params: list[StaticEnvParams],
    ued_params: UEDParams,
):
    def make_generate_and_expand(reset_fn):
        def _generate(rng):
            level = reset_fn(rng)
            return expand_env_state(level, static_env_params)

        return _generate

    reset_fns = [
        make_generate_and_expand(make_reset_fn_sample_kinetix_level(env_params, inner_statics, ued_params, None))
        for inner_statics in different_static_env_params
    ]

    def reset(rng):
        rng, _rng = jax.random.split(rng)
        return jax.lax.switch(
            jax.random.randint(_rng, (), 0, len(different_static_env_params)),
            reset_fns,
            rng,
        )

    return reset


def make_reset_fn_sample_empty_level(env_params: EnvParams, static_env_params: StaticEnvParams):
    def reset(rng):
        return create_empty_env(static_env_params)

    return reset
