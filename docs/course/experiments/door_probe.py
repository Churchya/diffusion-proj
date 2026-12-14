"""Post hoc door-frame diagnostic on development clip M_0017 only.

Measure horizontal displacement of the strongest visible near-vertical edge
in a fixed window after registration. Not a test metric or a general tracker.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from archived_clips import decode
from aligned_background import _features, _fit, _basis, _coords, _sample
from check_visible_background import _red
from visible_background import _expand, _phase, _translation, _matches_ring, _sample_frames


def probe(base):
    data = decode(base, 17)
    src, t = data["overlay"], 60
    masks = _red(src)
    reject = [_expand(m, 2) for m in masks]
    spectra = [_phase(f, m) for f, m in zip(src, reject)]
    target = _features(src[t], _expand(masks[t], 5))
    ring = np.where(_expand(masks[t], 22) & ~reject[t])
    step = max(1, len(ring[0])//4096)
    ring = ring[0][::step], ring[1][::step]
    candidates = []
    for i in _sample_frames(t, len(src)):
        shift = _translation(spectra[t], spectra[i], masks[t].shape)
        if shift is None or not _matches_ring(src[t], src[i], reject[i], ring, *shift):
            continue
        features = _features(src[i], _expand(masks[i], 5))
        model = _fit(target, features, reject[i], shift)
        if model is None:
            continue
        candidates.append((i, shift, model))
    # The following scoring window plays no role in fitting.
    gt = data["reference"][t]
    yy, xx = np.mgrid[20:120, 47:87]
    y, x = yy.ravel(), xx.ravel()
    basis = _basis(y, x, masks[t].shape)
    edge = np.abs(np.diff(gt[yy, xx].mean(axis=2), axis=1)).argmax(axis=1)
    rows = []
    for i, shift, model in candidates:
        whole = np.zeros((3, 2), dtype=np.float32)
        whole[0] = shift
        def disp(transform):
            ids, sy, sx = _coords(y, x, basis, transform, reject[i])
            pixels = np.full(len(y), np.nan)
            pixels[ids] = _sample(src[i], sy, sx).mean(axis=1)
            strips = pixels.reshape(yy.shape)
            gradient = np.abs(np.diff(strips, axis=1))
            gradient[~np.isfinite(gradient)] = -1
            loc = np.argmax(gradient, axis=1)
            visible = np.isfinite(strips[np.arange(len(edge)), edge])
            return loc-edge, visible
        before, v1 = disp(whole)
        after, v2 = disp(model)
        keep = v1 & v2
        if keep.any():
            rows.append(dict(donor=i, matched_lines=int(keep.sum()),
                             V1_median_horizontal_px=float(np.median(before[keep])),
                             V2_median_horizontal_px=float(np.median(after[keep])),
                             V1_median_absolute_px=float(np.median(np.abs(before[keep]))),
                             V2_median_absolute_px=float(np.median(np.abs(after[keep])))))
    return dict(clip="M_0017", frame=60, window_xywh=[47,20,40,100],
                scope="Post hoc on shared valid rows in a fixed edge window after 33-row trim.",
                donors=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--examples", type=Path, default=Path("examples/prove_m"))
    print(json.dumps(probe(p.parse_args().examples), indent=2))
