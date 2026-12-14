"""Post-hoc M_0006 visibility audit. No model, inference, or donor selection.

The paired clean reference is used ONLY to follow one manually marked
armrest position. The measured overlap describes this box, not a true
object mask, and not the fraction of armrest pixels recoverable by a method.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "course" / "experiments"))
from archived_clips import decode  # noqa: E402

# Marked on reference frame 68, after trimming the title. x, y, width, height.
BOX = 260, 155, 26, 26
# Use two surrounds to check the sensitivity of integer template matching.
SURROUNDS = [(249, 128, 303, 189), (240, 131, 313, 194)]


def integral_sums(a, h, w):
    ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return ii[h:, w:] + ii[:-h, :-w] - ii[h:, :-w] - ii[:-h, w:]


def track(gray, key, surround):
    """Template match in the paired reference using normalized correlation."""
    x1, y1, x2, y2 = surround
    template = gray[key, y1:y2, x1:x2]
    h, w = template.shape
    kernel = (template - template.mean()) / (template.std() * h * w)
    # Bound the search to the same row of seats, avoiding a repeated pattern.
    xmin, xmax = -32, 62
    ymin, ymax = -38, min(gray.shape[1] - y2, 30)
    offsets = []
    for frame in gray:
        window = frame[y1+ymin:y2+ymax, x1+xmin:x2+xmax]
        variance = (integral_sums(window**2, h, w) / (h*w)
                    - (integral_sums(window, h, w) / (h*w))**2)
        corr = fftconvolve(window, kernel[::-1, ::-1], mode="valid")
        corr /= np.sqrt(np.maximum(variance, 1e-9))
        j, i = np.unravel_index(corr.argmax(), corr.shape)
        offsets.append((xmin + i, ymin + j))
    return np.array(offsets)


def main():
    test = np.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(integral_sums(test, 2, 3), [[18, 24], [42, 48]])
    data = decode(ROOT / "examples" / "prove_m", 6)
    ids = data["frames"]
    if len(ids) != 76 or np.any(ids % 20 == 0):
        raise ValueError("Expected all 76 non-preview frames of M_0006")
    gray = data["reference"].astype(np.float32).mean(-1).astype(np.float64)
    r, g, b = data["overlay"].astype(np.int16).transpose(3, 0, 1, 2)
    red = (r > 102) & (r - g > 64) & (r - b > 64)
    tracks = [track(gray, np.searchsorted(ids, 68), rect) for rect in SURROUNDS]
    x, y, w, h = BOX
    for rect, offsets in zip(SURROUNDS, tracks):
        regions = np.stack([mask[y+dy:y+dy+h, x+dx:x+dx+w]
                            for mask, (dx, dy) in zip(red, offsets)])
        if regions.shape != (76, h, w):
            raise ValueError("Armrest box out of bounds")
        fraction = regions.mean(axis=(1, 2))
        print(f"Template {rect}: median overlap {np.median(fraction):.2%}, "
              f"minimum {fraction.min():.2%}, fully covered {int((fraction == 1).sum())}/76")
        if not (.78 < np.median(fraction) < .8 and fraction.min() > .5):
            raise ValueError("Review the M_0006 coverage note")
    print("Max template disagreement (x, y), px:", abs(tracks[0] - tracks[1]).max(0))


if __name__ == "__main__":
    main()
