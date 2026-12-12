"""Request-local Best Work refinement; ordinary chat never enters this policy."""
from __future__ import annotations

from .residual_loop import decoder_layer_loop_policy


def requested_layer_loop_policy(index, ordinary, refinement_pass=1, *, legacy=False):
    """Keep the initial baseline and alternating unlooped alternatives.

    Revision and synthesis are new, privately conditioned attempts. Their
    primary candidate needs refinement even when it is the only candidate.
    """
    if (type(index) is not int or not 0 <= index <= 16 or type(ordinary) is not bool
            or ordinary != (index == 0) or type(refinement_pass) is not int or not 0 <= refinement_pass <= 3):
        raise ValueError("Best Work loop policy lost its branch identity")
    if index % 2 == 0 and not (ordinary and not legacy and refinement_pass in (2, 3)):
        return None
    return {
        "version": 1 if legacy else 2, "method": "anchored-euler" if legacy else "anchored-midpoint",
        "steps": 2, "width": 4,
        "anchor": .5, "cache": "first", "integrationTime": 1,
    }


def best_work_layer_loop_policy(decoder, specification, refinement_pass=1, *, legacy=False):
    return decoder_layer_loop_policy(decoder, requested_layer_loop_policy(
        specification.index, specification.ordinary, refinement_pass, legacy=legacy))
