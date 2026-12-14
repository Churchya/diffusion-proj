"""Conservative, no-training background retrieval for mostly static short clips.

Only raw, visible source pixels are eligible. Scene changes, occlusions and
unreliable alignment are deliberate fallbacks to the existing OSOR output.
No clean references, learned parameters or external services are used.
"""
from __future__ import annotations

import numpy as np


def _expand(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square dilation via a summed-area table."""
    n = radius * 2 + 1
    a = np.pad(mask, ((radius + 1, radius), (radius + 1, radius)))
    a = a.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
    return a[n:, n:] - a[:-n, n:] - a[n:, :-n] + a[:-n, :-n] > 0


def _phase(rgb: np.ndarray, reject: np.ndarray) -> np.ndarray:
    # Diagonal differences avoid creating an artificial edge at the mask.
    lum = rgb.astype(np.float32).mean(axis=2)
    g = np.zeros_like(lum)
    valid = ~(reject[1:, 1:] | reject[:-1, :-1])
    g[:-1, :-1] = (lum[1:, 1:] - lum[:-1, :-1]) * valid
    return np.fft.rfft2(g).astype(np.complex64)


def _translation(target_fft, source_fft, shape):
    """Pixel shift from target to raw source. Reject ambiguous phase peaks."""
    cross = target_fft.conj() * source_fft
    cc = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-6), s=shape)
    y, x = np.unravel_index(cc.argmax(), shape)
    h, w = shape
    if cc[y, x] < max(0.05, 8 * cc.std()):
        return None
    return int(y - h if y > h // 2 else y), int(x - w if x > w // 2 else x)


def _matches_ring(target, source, reject, ring, dy, dx):
    """Verify the motion on unmasked pixels near the target, never in the hole."""
    y, x = ring
    h, w = reject.shape
    sy, sx = y + dy, x + dx
    ok = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    keep = np.where(ok)[0]
    keep = keep[~reject[sy[keep], sx[keep]]]
    if len(keep) < max(64, len(y) // 3):
        return False
    diff = target[y[keep], x[keep]].astype(np.int16) - source[sy[keep], sx[keep]]
    err = np.abs(diff).mean(axis=1)
    return np.mean(np.minimum(err, 36)) <= 9.0 and np.mean(err > 24) <= 0.12


def _sample_frames(t: int, count: int) -> list[int]:
    # Include distant references: nearby frames often still contain the object.
    if count <= 9:
        return [s for s in range(count) if s != t]
    near = {t + d for d in (-12, -4, 4, 12)}
    anchors = {0, count // 3, 2 * count // 3, count - 1}
    return sorted(s for s in near | anchors if 0 <= s < count and s != t)


def recover_visible_background(
    frames: np.ndarray,
    masks: np.ndarray,
    fallback: np.ndarray,
    effects: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use real RGB from two or more agreeing, unoccluded observations.

    frames, fallback: uint8 T,H,W,3. masks: binary T,H,W (nonzero = edit).
    effects: optional boolean T,H,W marking shadow/reflection or uncertain
    pixels that cannot be sources. Only the requested object mask may change.
    Returns a copy of fallback and a boolean map of source-backed pixels.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape != fallback.shape:
        raise ValueError("frames and fallback must have matching T,H,W,3 shapes")
    if frames.dtype != np.uint8 or fallback.dtype != np.uint8:
        raise ValueError("frames and fallback must be uint8")
    if masks.shape != frames.shape[:3] or (effects is not None and effects.shape != masks.shape):
        raise ValueError("masks and effects must match T,H,W")
    count, h, w = masks.shape
    out = fallback.copy()
    used = np.zeros_like(masks, dtype=bool)
    if count < 3 or not masks.any():
        return out, used

    reject = np.empty_like(used)
    spectra = []
    margin = max(2, round(min(h, w) / 128))
    for t, frame in enumerate(frames):
        unsafe = masks[t] != 0
        if effects is not None:
            unsafe |= effects[t] != 0
        reject[t] = _expand(unsafe, margin)
        spectra.append(_phase(frame, reject[t]))

    for t, frame in enumerate(frames):
        edit = masks[t] != 0
        if not edit.any():
            continue
        y, x = np.where(edit)
        ring = np.where(_expand(edit, max(12, min(h, w) // 10)) & ~reject[t])
        step = max(1, len(ring[0]) // 4096)
        ring = (ring[0][::step], ring[1][::step])
        votes = []
        for s in _sample_frames(t, count):
            shift = _translation(spectra[t], spectra[s], (h, w))
            if shift is None:
                continue
            dy, dx = shift
            if not _matches_ring(frame, frames[s], reject[s], ring, dy, dx):
                continue
            sy, sx = y + dy, x + dx
            idx = np.where((sy >= 0) & (sy < h) & (sx >= 0) & (sx < w))[0]
            idx = idx[~reject[s, sy[idx], sx[idx]]]
            if not len(idx):
                continue
            sample = np.full((len(x), 3), np.nan, dtype=np.float32)
            sample[idx] = frames[s, sy[idx], sx[idx]]
            votes.append(sample)
        if len(votes) < 2:
            continue
        # Use only real observations. Require a majority agreeing in all channels,
        # then copy the actual observation nearest the consensus, not a blur.
        rgb = np.stack(votes)
        n = np.isfinite(rgb[:, :, 0]).sum(axis=0)
        good = np.where(n >= 2)[0]
        if not len(good):
            continue
        choices = rgb[:, good, :]
        center = np.nanmedian(choices, axis=0)
        err = np.max(np.abs(choices - center), axis=2)
        err[~np.isfinite(err)] = np.inf
        agree = (err <= 12).sum(axis=0)
        valid = (agree >= 2) & (3 * agree >= 2 * n[good])
        take = good[valid]
        best = err[:, valid].argmin(axis=0)
        out[t, y[take], x[take]] = rgb[best, take].astype(np.uint8)
        used[t, y[take], x[take]] = True
    return out, used
