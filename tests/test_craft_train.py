import jax.numpy as jnp

from playgrad.craft_train import BUTTONS, REQUESTS, fit, inputs, logits, samples


def test_recipe_choice_mask_and_imitation():
    scenes, _ = samples(1024, 32)
    x = inputs(scenes)
    labels = jnp.asarray([s["book"].index(s["request"]) for s in scenes])
    w, before, after = fit(jnp.zeros((len(REQUESTS), len(BUTTONS))), *x, labels)
    scores = logits(w, *x)
    assert after < before
    assert jnp.all(jnp.argmax(scores, axis=1) == labels)
    assert jnp.all(jnp.isneginf(scores) == (x[1] < 0))
