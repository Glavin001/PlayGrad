from types import SimpleNamespace

import numpy as np
import pytest

from playgrad.files import read, sha
from playgrad.kinetix_tape import from_cpu, from_gpu
from playgrad.levels import Level
from scripts.check_kinetix_tape import LEVELS, ROOT, cases, gpu_layout, verify


@pytest.mark.parametrize("name", LEVELS)
def test_cpu_tape_and_pinned_entities(name):
    level = Level(name)
    tape, outputs = cases(level)
    gpu_layout(level, tape)
    file = ROOT / (name.replace("/", "-") + "-native.npz")
    report = read("reports/kinetix-tape.json")
    assert report["oracle_sha256"] == sha("upstream/Kinetix/kinetix/environment/env.py")
    with np.load(file, allow_pickle=False) as data:
        results = verify(level, tape, outputs, dict(data))
    assert results["scoring_pairs"] == report["levels"][name]["scoring_pairs"]
    assert results["timeouts"] == 1
    assert results["entity_fields"] == 11


def test_post_substep_callback_does_not_mutate_physics():
    level = Level(LEVELS[0])
    state = level.reset()
    state["q"][6:8] = state["q"][:2]
    recorded = []

    def overwrite(q, v, contacts):
        recorded.append(len(contacts))
        q.fill(np.nan)
        v.fill(np.nan)
        for pair in contacts:
            pair.clear()

    action = [.7] * 6
    expected = level.step(state, action)
    assert level.step(state, action, on_substep=overwrite) == expected
    assert len(recorded) == 2 and sum(recorded) > 0


def test_unknown_input_contacts_and_malformed_gpu_pair():
    level = Level(LEVELS[0])
    after, tape = from_cpu(level, level.reset(), 8)
    _, second = from_cpu(level, after, 8)
    assert tape["previous_known"][0] and not second["previous_known"][0]
    q = np.zeros((1, 2, level.model.nv))
    with pytest.raises(ValueError, match="contact table"):
        from_gpu(level, SimpleNamespace(), np.zeros((1, 6)), q, q,
                 np.full((1, 2, 1), level.model.npair), np.zeros((1, 2, 1)))
