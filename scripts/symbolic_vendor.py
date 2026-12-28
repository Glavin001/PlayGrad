"""Extract only the three upstream forward feature constructors from the pinned checkout."""
from pathlib import Path
import subprocess


def source():
    root=Path("upstream/Kinetix")
    revision=dict(line.split() for line in Path("locks/sources.txt").read_text().splitlines())["FLAIROx/Kinetix"]
    def section(name,start,end=None):
        text=subprocess.check_output(["git","-C",str(root),"show",f"{revision}:kinetix/render/renderer_symbolic_{name}.py"],
                                     text=True)
        return text[text.index(start):text.index(end) if end else None].rstrip()
    common=section("common","def _get_base_shape_features")
    flat=section("flat","def _get_symbolic_features","def make_inverse_render_symbolic")
    graph=section("entity","class EntityObservation:","def make_inverse_render_entity")
    graph=graph.replace("class EntityObservation:","class EntityObservation(NamedTuple):")
    return f'''"""Kinetix forward observations, MIT license, see notices/Kinetix.txt.
Copyright 2024 Michael Matthews. Extracted at {revision}.
Regenerate with scripts/symbolic_vendor.py. Type hints are postponed, and the
result is a NamedTuple. No simulator, environment wrapper or inverse renderer.
"""
from __future__ import annotations
from typing import Callable, NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

from .observations import get_pairwise_interaction_indices


{common}


{flat}


{graph}
'''


if __name__=="__main__":
    Path("playgrad/_kinetix_features.py").write_text(source())
