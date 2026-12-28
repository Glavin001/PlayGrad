"""Check dynamic checkpoint replay against the static MLP at archived parameters."""

from pathlib import Path

import jax
import numpy as np
import pytest

from reference.critic_direction import forward, prepare_weights
from reference.h4_critic import network, weights
from scripts.critic_direction import RUN
from scripts.critic_panel import row


def test_dynamic_models_match_constant_weights():
    tree = weights()
    params = prepare_weights(tree)
    x = np.random.default_rng(0).normal(size=(1024, 4)).astype(np.float32)
    run = jax.jit(forward)
    for p, (layers, norm) in zip(
        params,
        ((tree["actor"]["net"], tree["actor"]["obs_norm"]), (tree["critic"], tree["cnorm"])),
        strict=True,
    ):
        fixed = jax.jit(lambda x, layers=layers, norm=norm: network(layers, norm, x))
        np.testing.assert_allclose(run(p, x), fixed(x), rtol=1e-6, atol=1e-6)
        # Feed different *values* at unchanged shapes to detect closed-over leaves.
        layers_new = [*layers[:-1], (layers[-1][0], layers[-1][1] + 0.25)]
        np.testing.assert_allclose(
            run((layers_new, *p[1:]), x) - run(p, x), 0.25, rtol=0, atol=1e-6
        )


def test_cuda_panel_refuses_to_label_local_fd_as_an_adjoint():
    root = Path("reports/critic-direction")
    with pytest.raises(ValueError, match="expected a CUDA adjoint"):
        row(RUN, root, root, 256)
