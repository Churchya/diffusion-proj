"""Fix label-free replay windows from the input overlays, never model errors."""
import numpy as np
from scipy.ndimage import maximum_filter


def block_sum(a, side):
    ii = np.pad(a.astype("i8").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return ii[side:, side:] + ii[:-side, :-side] - ii[side:, :-side] - ii[:-side, side:]


def avoid_edges(score):
    score[:4] = score[-4:] = -1
    score[:, :4] = score[:, -4:] = -1
    y, x = np.unravel_index(score.argmax(), score.shape)
    return int(x), int(y)


def select_windows(overlay, frames, mask):
    """16 uninterrupted frames; tie break on total coverage, then earlier time."""
    chosen = {}
    for i in range(len(mask) - 15):
        if frames[i+15] - frames[i] != 15:
            continue
        m = mask[i:i+16]
        occupancy = m.sum(0)
        moving = (m[:3].sum(0) >= 2) & (m[-3:].sum(0) < 2)
        for label, support in [("motion", moving), ("stable", occupancy >= 14)]:
            key = (int(support.sum()), int(occupancy.sum()), -i)
            if label not in chosen or key > chosen[label][0]:
                chosen[label] = key, i, support, occupancy
    result = {}
    for label, (_, i, support, occupancy) in chosen.items():
        # Lexicographic by support, occupancy and then row major. No model or GT input.
        values = block_sum(support, 128)
        x, y = avoid_edges(values * (16 * 128**2 + 1) + block_sum(occupancy, 128))
        result[label] = dict(first=int(frames[i]), x=x, y=y, side=128, supported=bool(values[y, x]))
    # A third control uses an 80 px fully unmasked region during the motion window.
    # It is reported separately; it never competes in the 128 px comparison.
    i = chosen["motion"][1]
    dilated = maximum_filter(mask[i:i+16].any(0), size=25, mode="constant")
    invalid = block_sum(dilated, 80) > 0
    arr = overlay[i:i+16].astype("i2")
    texture = np.zeros(mask.shape[1:], dtype="i4")
    texture[1:] += abs(np.diff(arr, axis=1)).sum(-1).clip(0, 60).sum(0).astype("i4")
    texture[:, 1:] += abs(np.diff(arr, axis=2)).sum(-1).clip(0, 60).sum(0).astype("i4")
    scores = block_sum(texture, 80)
    scores[invalid] = -1
    x, y = avoid_edges(scores)
    result["background"] = dict(first=int(frames[i]), x=x, y=y, side=80, supported=bool(scores[y, x] >= 0))
    return result
