"""Conservative visible-background transfer under changing illumination.

This post-hoc extension depends on the frozen donor_atlas.py. Registration
uses visible texture. The visible-collar color check excludes a temporal
block around each target. Projection uses all accepted, unmasked source
observations. The clean reference is unavailable to this module.
"""
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter

import donor_atlas as atlas


def _probe_locations(edit, bad, width):
    """Small visible collar; erode before using finite differences."""
    clean = ~maximum_filter(bad, size=3)
    ring = maximum_filter(edit, size=width * 2 + 1) & clean
    y, x = np.where(ring)
    if not len(y):
        y, x = np.where(clean)
    take = np.linspace(0, len(y)-1, min(512, len(y)), dtype=int)
    return y[take], x[take]


def _probe(t, frames, edit, bad, poses, fields, model, use):
    """Predict nearby visible sites from distant observations only.

    Returns support, large discrepancies before and after a one-pixel
    search, and mean absolute RGB error after that search.
    """
    h, w = edit.shape[1:]
    y, x = _probe_locations(edit[t], bad[t], max(12, min(h, w) // 8))
    if len(y) < 32:
        return (0., 1., 1., 255.)
    inv = np.linalg.inv(poses[t])
    pts = inv @ np.stack([y, x, np.ones_like(y)])
    if fields[t] is not None:
        nominal = pts[:2].copy()
        for _ in range(4):
            pts[:2] = nominal - inv[:2, :2] @ model.evaluate(fields[t], pts)
    candidates = use[np.abs(use - t) > len(edit) // 8]
    if len(candidates) < 2:
        return (0., 1., 1., 255.)
    take = np.linspace(0, len(candidates)-1, min(20, len(candidates)), dtype=int)
    samples = np.full((len(y), len(take), 3), -1, np.float32)
    for j, s in enumerate(candidates[take]):
        ids, values = atlas._visible(frames[s], bad[s], poses[s], pts, fields[s], model)
        samples[ids, j] = values
    estimate = atlas._appearance(samples)
    valid = estimate[:, -1] >= .35
    support = float(valid.mean())
    if valid.sum() < 32:
        return (support, 1., 1., 255.)
    color = estimate[valid, :3] / estimate[valid, -1:]
    y, x = y[valid], x[valid]
    diff = np.abs(color - frames[t, y, x]).mean(axis=-1)
    nearest = diff.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            u, v = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
            cand = np.abs(color - frames[t, u, v]).mean(axis=-1)
            nearest = np.minimum(cand, nearest)
    return (support, float((diff > 16).mean()), float((nearest > 12).mean()),
            float(nearest.mean()))


def _tabulate(frames, bad, poses, use, grid, pts, fields, model):
    """Store an empirical color uncertainty alongside each atlas sample."""
    table = np.zeros((*grid.shape, 5), np.float32)
    values = np.empty((pts.shape[1], 5), np.float32)
    for start in range(0, len(values), 8192):
        block = pts[:, start:start+8192]
        raw = np.full((block.shape[1], len(use), 3), -1, np.float32)
        for j, t in enumerate(use):
            ids, c = atlas._visible(frames[t], bad[t], poses[t], block, fields[t], model)
            raw[ids, j] = c
        obs = atlas._appearance(raw)
        color = obs[:, :3] / np.maximum(obs[:, 3:], 1e-6)
        valid = raw[:, :, 0] >= 0
        discrepancy = np.abs(raw - color[:, None]).mean(-1)
        spread = np.sum(valid * discrepancy, axis=1) / np.maximum(1, valid.sum(axis=1) - 1)
        # Do not treat sensor noise as scene motion. The usual independent
        # noise reduction 1/sqrt(n) applies only to consistent observations.
        # Cap it at four and taper it out for spreads on the scale of the
        # robust color kernel. This is a heuristic, not an independence claim.
        stable = np.clip((8 - spread) / 4, 0, 1)
        observations = np.minimum(valid.sum(axis=1), 4)
        attenuation = 1 + stable * (np.sqrt(observations) - 1)
        values[start:start+len(obs), :4] = obs
        values[start:start+len(obs), 4] = obs[:, 3] * spread / np.maximum(1, attenuation)
    table[grid] = values
    return table


def _select(table, queries, edit, fallback, probes):
    """Apply a conservative estimated-gain gate over local patches.

    The triangle inequality gives |B-G|-|C-G| >= |B-C| - 2|C-G|.
    The unknown last term uses two observable risk proxies, not GT:
    temporal disagreement and nearby visible transfer error. No statistical
    guarantee is implied; the scene may change behind an occluder.
    """
    out = fallback.copy()
    used = np.zeros_like(edit)
    width = max(9, 2 * (min(edit.shape[1:]) // 32) + 1)
    for t, (y, x, points) in queries.items():
        obs = atlas._sample(table, *points)
        weight = obs[:, 3]
        ok = weight >= .35
        if not ok.any():
            continue
        y, x, weight = y[ok], x[ok], weight[ok]
        color = obs[ok, :3] / weight[:, None]
        prior = fallback[t, y, x].astype(np.float32)
        delta = color - prior
        # Proxy registration error uses the collar's 1-pixel-robust
        # residual; small zero-mean noise is handled by donor agreement.
        spread = np.maximum(probes[t, 3], obs[ok, 4] / weight)
        # The common factor (number of supported pixels in the patch)
        # cancels in the local ratio. Risk-free pixels transfer fully.
        raw = np.zeros((*edit.shape[1:], 2), np.float32)
        raw[y, x, 0] = np.abs(delta).mean(axis=1) * weight
        raw[y, x, 1] = spread * weight
        signal, risk = uniform_filter(raw, (width, width, 1))[y, x].T
        ratio = signal / np.maximum(2*risk, 1e-6)
        trust = np.where(risk < 1e-5, 1, np.clip(ratio-1, 0, 1))
        alpha = weight * trust
        out[t, y, x] = np.rint(prior + alpha[:, None] * delta).clip(0, 255).astype(np.uint8)
        used[t, y, x] = alpha > 0
    return out, used


def _predict(frames, masks, fallback, effects=None, log=None):
    n, h, w = masks.shape
    edit = masks != 0
    if n < 3 or min(h, w) < 16 or not edit.any():
        return fallback.copy(), np.zeros_like(edit)
    unsafe = edit if effects is None else edit | (effects != 0)
    bad = atlas._untrusted_donors(frames, unsafe, fallback)
    poses, quality, fields, model = atlas._pose(frames, maximum_filter(bad, size=(1, 7, 7)))
    use = np.flatnonzero(quality >= .5)
    probes = np.zeros((n, 4))
    trusted = np.zeros(n, dtype=bool)
    for t in use:
        support, tail, distant, risk = _probe(t, frames, edit, bad, poses, fields, model, use)
        probes[t] = support, tail, distant, risk
        trusted[t] = support >= .25 and tail <= .20 and distant <= .10
    use = np.flatnonzero(trusted)
    if log is not None:
        log.update(quality=quality, probes=probes, trusted=trusted.copy())
    # A shot is one memory unit: if we cannot even transfer its nearby
    # visible pixels reliably on nine frames in ten, do not let sporadic
    # acceptance create temporal jumps. Failed registrations count as unsafe.
    if len(use) < max(3, int(np.ceil(.9 * n))):
        return fallback.copy(), np.zeros_like(edit)
    coords = atlas._atlas_coords(poses, use, edit, fields, model)
    if coords is None:
        return fallback.copy(), np.zeros_like(edit)
    queries, grid, pts = coords
    tab = _tabulate(frames, bad, poses, use, grid, pts, fields, model)
    return _select(tab, queries, edit, fallback, probes)


def recover(frames, masks, fallback, effects=None):
    """Correct one short shot or retain fallback where observations are unsafe.

    frames/fallback: uint8 T,H,W,3 RGB arrays. masks/effects: T,H,W, where
    nonzero means an edit target or unreliable donor, respectively.
    Returns a new uint8 video and a Boolean donor-usage map. The method is
    bidirectional; every pixel outside the edit remains equal to fallback.
    """
    if (frames.ndim != 4 or frames.shape[-1] != 3 or fallback.shape != frames.shape or
            frames.dtype != np.uint8 or fallback.dtype != np.uint8):
        raise ValueError("expected matching uint8 T,H,W,3 videos")
    if masks.shape != frames.shape[:3] or (effects is not None and effects.shape != masks.shape):
        raise ValueError("expected T,H,W masks")
    return _predict(frames, masks, fallback, effects)
