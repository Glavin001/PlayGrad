"""RGB model contract, split hygiene and no-simulator inference portability."""

import hashlib
import json
import shutil
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from playgrad import visual_policy as visual
from playgrad import visual_train as training


def test_policy_is_standalone(tmp_path):
    np.savez(tmp_path / "student.npz", **training.initialize(73))
    shutil.copyfile(visual.__file__, tmp_path / "visual_policy.py")
    code = """
import sys
import numpy as np
from visual_policy import load, TASKS, THRUST,AIM,GALLERY,BOOK
predict=load("student.npz")
rgb=np.zeros((96,96,3),np.uint8)
actions={task:predict(task,rgb) for task in TASKS}
assert 0<=actions[THRUST][4]<=1
assert actions[AIM][2]==actions[GALLERY][2]==1
assert 0<=actions[BOOK]["index"]<15
assert not {"playgrad","jax","mujoco","nablapo"} & set(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, check=True, env={"OPENBLAS_NUM_THREADS": "1"}
    )


def test_pixel_contract_and_numeric_parity():
    pixels = np.random.default_rng(53).integers(0, 256, (2, 96, 96, 3), dtype=np.uint8)
    params = training.initialize(17)
    with pytest.raises(ValueError):
        visual.describe(pixels.astype(float))
    for book in (True, False):
        tokens = visual.describe(pixels, book=book)
        assert tokens.shape == (2, 16 if book else 1, visual.WIDTH)
        n = visual.forward(params, tokens)
        j = visual.forward(params, jnp.asarray(tokens), jnp)
        np.testing.assert_allclose(n, j, atol=2e-6)
    # Row-major recipe order, with the request encoded in the first token.
    pixels[:, :16, 32:64] = pixels[:, 32:48, 64:96]
    tiles = visual.describe(pixels, book=True)
    np.testing.assert_array_equal(tiles[:, 0], tiles[:, 6])


def test_bad_dataset_rejected(tmp_path):
    frames = np.zeros((2, 96, 96, 3), np.uint8)
    np.savez(tmp_path / "frames.npz", rgb=frames)
    labels = [
        {
            "index": i,
            "task": visual.GALLERY,
            "seed": i,
            "split": split,
            "rgb_sha256": hashlib.sha256(frames[i]).hexdigest(),
        }
        for i, split in enumerate(("train", "test"))
    ]

    def write():
        (tmp_path / "labels.jsonl").write_text("\n".join(map(json.dumps, labels)))

    write()
    with pytest.raises(ValueError, match="across splits"):
        training.dataset(tmp_path)
    labels[0]["index"] = 9
    write()
    with pytest.raises(ValueError, match="label"):
        training.dataset(tmp_path)


def test_holdout_has_no_gallery_labels():
    n = 4
    pools = {visual.AIM: (np.ones((n, 1, visual.WIDTH)), np.ones((n, 2)))}
    x, t, _, _ = training.minibatch(np.random.default_rng(42), pools)
    assert x[training.BATCH : 2 * training.BATCH].any()
    assert not x[2 * training.BATCH :].any() and not t[2].any()
