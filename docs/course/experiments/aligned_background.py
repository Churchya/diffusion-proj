"""Opt-in CPU pilot: align visible texture, then abstain near unsupported edges.

All functions consume only sensed pixels, object masks and an existing output.
No GT, clip identifiers, tuning by video or online services.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from visible_background import _expand, _phase, _sample_frames, _translation


def _features(image, reject):
    grey = image.astype(np.float32).mean(axis=2)
    pyramid = []
    for sigma in (2.2, 0.8):
        smooth = gaussian_filter(grey, sigma)
        gy, gx = np.gradient(smooth)
        mag = gy**2 + gx**2
        # Choose visible, textured locations distributed across the frame.
        y, x = np.where((mag > 2.0) & ~reject)
        if len(y) > 1800:
            take = np.linspace(0, len(y)-1, 1800, dtype=int)
            y, x = y[take], x[take]
        pyramid.append((np.stack((smooth, gy, gx), axis=-1), y, x))
    return pyramid


def _basis(y, x, shape):
    h, w = shape
    return np.column_stack((np.ones_like(y), y/h-0.5, x/w-0.5)).astype(np.float32)


def _coords(y, x, basis, model, reject):
    dy, dx = (basis @ model).T
    sy, sx = y + dy, x + dx
    h, w = reject.shape
    ids = np.flatnonzero((sy >= 0) & (sy < h-1) & (sx >= 0) & (sx < w-1))
    iy, ix = sy[ids].astype(int), sx[ids].astype(int)
    # Never interpolate across a masked, out-of-frame or effect pixel.
    clean = ~(reject[iy, ix] | reject[iy+1, ix] | reject[iy, ix+1] | reject[iy+1, ix+1])
    return ids[clean], sy[ids[clean]], sx[ids[clean]]


def _sample(image, y, x):
    iy, ix = y.astype(int), x.astype(int)
    wy, wx = (y-iy).astype(np.float32)[:, None], (x-ix).astype(np.float32)[:, None]
    return ((1-wy)*((1-wx)*image[iy, ix] + wx*image[iy, ix+1])
            + wy*((1-wx)*image[iy+1, ix] + wx*image[iy+1, ix+1]))


def _fit(target, source, reject, shift):
    """Coarse-to-fine robust image alignment. Fit six geometric parameters."""
    model = np.zeros((3, 2), dtype=np.float32)
    model[0] = shift
    reg = np.diag([1, 18, 18, 1, 18, 18]).astype(np.float32)
    for (it, y, x), (js, _, _) in zip(target, source):
        q = _basis(y, x, reject.shape)
        for _ in range(7):
            ids, sy, sx = _coords(y, x, q, model, reject)
            if len(ids) < 96:
                return None
            val, gy, gx = _sample(js, sy, sx).T
            residual = it[y[ids], x[ids], 0] - val
            jac = np.column_stack((q[ids]*gy[:, None], q[ids]*gx[:, None]))
            weighted = jac.T * (1 / (1 + (residual/12)**2))
            delta = np.linalg.solve(weighted @ jac + reg, weighted @ residual)
            change = delta.reshape(2, 3).T
            model += change
            if np.max(np.abs(change)) < .04:
                break
    # Reject implausible scale/shear or a fit far from the coarse motion.
    if not np.all(np.isfinite(model)) or np.max(np.abs(model[0]-shift)) > 12:
        return None
    h, w = reject.shape
    if np.max(np.abs(model[1:]/np.array([[h], [w]]))) > .14:
        return None
    return model


def _nearby_support(frame, donor, ring, blocked, model, edit_y, edit_x):
    """Measure *visible* error near each edit rather than one clip-wide score."""
    y, x, q = ring
    ids, sy, sx = _coords(y, x, q, model, blocked)
    if len(ids) < max(64, len(y)//4):
        return None
    truth = frame[y[ids], x[ids]]
    diff = np.abs(_sample(donor, sy, sx) - truth).mean(axis=1)
    if np.minimum(diff, 36).mean() > 9 or (diff > 24).mean() > .12:
        return None
    # Count support and outliers on a small grid, allowing local fallback.
    h, w = blocked.shape
    cell = max(6, round(min(h, w)/20))
    shape = ((h + cell - 1)//cell, (w + cell - 1)//cell)
    codes = y[ids]//cell * shape[1] + x[ids]//cell
    def pool(values):
        bins = np.bincount(codes, weights=values, minlength=shape[0]*shape[1])
        return uniform_filter(bins.reshape(shape).astype(float), size=7,
                              mode="constant")[edit_y//cell, edit_x//cell] * 49
    n = pool(None)
    return ((n >= 24) & (pool(np.minimum(diff, 36)) <= n*8)
            & (pool(diff > 20) <= n*.12))


def recover_aligned_background(frames, masks, fallback, effects=None):
    """Restore only confirmed, visible observations. Shape contract matches V1."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape != fallback.shape:
        raise ValueError("frames and fallback must have matching T,H,W,3 shapes")
    if frames.dtype != np.uint8 or fallback.dtype != np.uint8:
        raise ValueError("frames and fallback must be uint8")
    if masks.shape != frames.shape[:3] or (effects is not None and effects.shape != masks.shape):
        raise ValueError("masks and effects must match T,H,W")
    count, h, w = masks.shape
    out = fallback.copy()
    used = np.zeros_like(masks, dtype=bool)
    if count < 3 or not masks.any() or min(h, w) < 8:
        return out, used

    margin = max(2, round(min(h, w)/128))
    reject, features, spectra = [], [], []
    for t, rgb in enumerate(frames):
        unsafe = masks[t] != 0
        if effects is not None:
            unsafe |= effects[t] != 0
        reject.append(_expand(unsafe, margin))
        spectra.append(_phase(rgb, reject[-1]))
        features.append(_features(rgb, _expand(unsafe, margin+3)))

    for t, frame in enumerate(frames):
        edit = masks[t] != 0
        y, x = np.where(edit)
        if len(y) == 0:
            continue
        q = _basis(y, x, (h, w))
        ry, rx = np.where(_expand(edit, max(12, min(h, w)//10)) & ~reject[t])
        step = max(1, len(ry)//4096)
        ry, rx = ry[::step], rx[::step]
        ring = (ry, rx, _basis(ry, rx, (h, w)))
        votes = []
        for s in _sample_frames(t, count):
            shift = _translation(spectra[t], spectra[s], (h, w))
            if shift is None:
                continue
            model = _fit(features[t], features[s], reject[s], shift)
            if model is None:
                continue
            near = _nearby_support(frame, frames[s], ring, reject[s], model, y, x)
            if near is None or not np.any(near):
                continue
            ids, sy, sx = _coords(y, x, q, model, reject[s])
            valid = near[ids]
            if not np.any(valid):
                continue
            values = np.full((len(y), 3), np.nan, dtype=np.float32)
            values[ids[valid]] = _sample(frames[s], sy[valid], sx[valid])
            votes.append(values)
        if len(votes) < 2:
            continue

        rgb = np.stack(votes)
        n = np.isfinite(rgb[:, :, 0]).sum(axis=0)
        enough = np.flatnonzero(n >= 2)
        if len(enough) == 0:
            continue
        obs = rgb[:, enough]
        center = np.nanmedian(obs, axis=0)
        err = np.max(np.abs(obs - center), axis=2)
        err[~np.isfinite(err)] = np.inf
        agree = (err <= 12).sum(axis=0)
        ok = (agree >= 2) & (3*agree >= 2*n[enough])
        take = enough[ok]
        chosen = err[:, ok].argmin(axis=0)
        out[t, y[take], x[take]] = np.rint(rgb[chosen, take]).clip(0, 255).astype(np.uint8)
        used[t, y[take], x[take]] = True
    return out, used
