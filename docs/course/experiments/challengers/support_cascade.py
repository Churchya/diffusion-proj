"""One fixed support cascade for short, offline, single-shot videos.

Exploratory combination of the frozen guarded donor atlas and guarded
residual estimator, not an end-to-end model. Both receive the *same*
observed frames, edit masks and previous prediction. The first method's
actual support map alone controls the routing: no clip IDs, scores,
reference images or post-hoc thresholds are used.
"""
import numpy as np

import guarded_donor_atlas
import guarded_residual


def combine(first, second):
    """Prefer donor-backed values. An equal-valued edit can still be supported."""
    atlas, visible = first
    residual, consensus = second
    out = residual.copy()
    out[visible] = atlas[visible]
    return out, np.logical_or(visible, consensus)


def recover(frames, masks, fallback):
    """Return uint8 THW3 RGB and bool THW support, preserving fallback elsewhere."""
    first = guarded_donor_atlas.recover(frames, masks, fallback)
    second = guarded_residual.recover(frames, masks, fallback)
    return combine(first, second)
