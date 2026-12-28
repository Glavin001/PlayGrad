import numpy as np
import pytest
from pathlib import Path
from playgrad.inference import load
from playgrad.evaluate import policy


@pytest.mark.parametrize("name,n", [("aim", 2), ("thrust", 1), ("aim2d", 2)])
def test_isolated_policy(name, n):
    folder = Path("reports/pilot")/name
    x = np.random.default_rng(10).normal(size=(17,n)).astype("f")
    np.testing.assert_allclose(load(folder,128)(x), policy(folder,128)(x), atol=2e-6)
    with pytest.raises(ValueError):
        load(folder,128)(x[:, :0])
