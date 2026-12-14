"""Disocclusion-backed, motion-registered residual correction for archived erasures.

Correction is restricted to a user-supplied mask. Only the raw images,
their masks and a corresponding video erasure enter the computation. The
mask can have false positives, e.g. a naturally red patch in a tinted preview.
No ground truth, archive identifiers, model updates or external services.
A clean donor is a visible observation that the eraser itself did not modify.
We also examine other *outputs* to infer when the current reconstruction is
an outlier, but never present their hallucinations as visible pixels.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter
from aligned_background import _features, _fit, _sample
from visible_background import _expand, _phase, _translation


def _matrix(model, shape):
    h, w = shape
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] += model[1:].T / np.array([h, w])
    out[:2, 2] = model[0] - .5*(model[1]+model[2])
    return out


def _track(raw, masks, fallback):
    # Single common coordinate system avoids independent donor wobble.
    # Visible background texture is tracked, not the object or its shadow.
    T, h, w = masks.shape
    reject = np.array([_expand(m, 2) for m in masks])
    mid = T//2
    order = [*range(mid+1, T), *range(mid-1, -1, -1)]
    basis = np.eye(3, dtype=np.float64)
    mats = [None]*T
    mats[mid] = basis
    phase = [_phase(im, r) for im, r in zip(raw, reject)]
    def prepare(t):
        # Never depend on the contents of a provided object mask.
        aligned = np.where(masks[t, :, :, None], fallback[t], raw[t])
        return _features(aligned, _expand(masks[t], 6))
    key = prepare(mid)
    y, x = key[-1][1:]
    if len(y) < 96:
        return mats, reject
    for t in order:
        prev = mats[t - 1 if t > mid else t + 1]
        shift = _translation(phase[mid], phase[t], (h, w))
        if shift is None:
            if prev is None:
                continue
            cy, cx = h/2, w/2
            shift = (prev[:2, :2]-basis[:2, :2]) @ [cy, cx] + prev[:2, 2]
        model = _fit(key, prepare(t), reject[t], shift)
        if model is None:
            continue
        M = _matrix(model, (h, w))
        if .65 < np.linalg.det(M[:2, :2]) < 1.5:
            mats[t] = M
    return mats, reject


def _interior(y, x, h, w):
    return np.flatnonzero((y >= 0) & (x >= 0) & (y < h-1) & (x < w-1))


def _clean(y, x, reject):
    iy, ix = y.astype(int), x.astype(int)
    return ~(reject[iy, ix] | reject[iy+1, ix] | reject[iy, ix+1] | reject[iy+1, ix+1])


def _robust_center(samples, weights):
    # Downweight incompatible observations without averaging every texture.
    total = weights.sum(axis=0)
    denom = np.maximum(total, 1.e-6)
    mean = np.einsum('tnc,tn->nc', samples, weights) / denom[:, None]
    for radius in (14, 5):
        delta = np.abs(samples-mean[None]).mean(axis=2)
        w = weights / np.maximum(1., delta / radius)
        mean = np.einsum('tnc,tn->nc', samples, w) / np.maximum(w.sum(axis=0), 1.e-6)[:, None]
    mad = (weights*np.minimum(np.abs(samples-mean[None]).mean(axis=2), 35)).sum(axis=0) / denom
    return mean, mad, total


def _light_witness(target, donor, bins, shape):
    """Count coherent multiplicative changes on co-visible background.

    A darkening is suspicious when brightness changes strongly but the
    normalized RGB direction stays nearly constant. Require changes across
    a patch to avoid triggering from one high-contrast misregistered edge.
    """
    t = target.mean(axis=1)
    d = donor.mean(axis=1)
    ratio = (d+1.)/(t+1.)
    chroma = np.abs(donor-ratio[:,None]*target).mean(axis=1)
    changed = ((np.abs(t-d)>18) & ((ratio<.80) | (ratio>1.25)) &
               (chroma < 5. + .045*d))
    n = np.bincount(bins,minlength=np.prod(shape))
    moved = np.bincount(bins,weights=changed,minlength=len(n))
    enough = n>=3
    # Ignore isolated high-contrast edges caused by parallax. A real light
    # shift tends to occupy several neighboring cells with the same sign.
    darker = np.bincount(bins,weights=changed & (d<t),minlength=len(n))
    brighter = moved-darker
    def block(v):
        seed = enough & (v>.30*n)
        support = uniform_filter(seed.reshape(shape).astype(np.float32),3,mode="constant")
        return seed & (support.ravel()>=.4)
    coherent = block(darker)|block(brighter)
    # Fraction of reliable cells showing a broad coherent light change.
    return float(coherent.sum()/max(1,enough.sum()))


def _support(frame, source, blocked, M, grid):
    # Visible agreement is measured in the unedited ring. A lighting shift
    # or a shadow that moved with the object should not become a clean donor.
    y, x, bins, shape, lookup, scale = grid
    sy, sx = M[:2, :2] @ np.stack((y, x)) + M[:2, 2, None]
    ii = _interior(sy, sx, *frame.shape[:2])
    ii = ii[_clean(sy[ii], sx[ii], blocked)]
    if len(ii) < 40:
        return np.zeros(len(lookup), np.float32), 0.
    q = frame[y[ii], x[ii]].astype(np.float32)
    donor = _sample(source, sy[ii], sx[ii])
    light = _light_witness(q, donor, bins[ii], shape)
    delta = donor - q
    err = np.mean(np.abs(delta), axis=1)
    def sums(a):
        z = np.bincount(bins[ii], weights=a, minlength=np.prod(shape)).reshape(shape)
        return (uniform_filter(z.astype(np.float32), scale, mode="constant")*scale**2).ravel()[lookup]
    n = sums(None)
    cost = sums(np.minimum(err, 32))/np.maximum(n, 1.)
    p = sums(err>18)/np.maximum(n, 1.)
    global_cost = np.mean(np.minimum(err, 32))
    # Unknown interior may inherit good image-wide support, but not a vetoed one.
    cost = np.where(n>=16, cost, global_cost+2)
    p = np.where(n>=16, p, np.mean(err>18)+.03)
    geometric = np.minimum(np.clip((11-cost)/6, 0, 1), np.clip((.22-p)/.14, 0, 1))
    return geometric, light


def _grid(target_ok, iy, ix):
    h, w = target_ok.shape
    y, x = np.where(target_ok)
    step = max(1, len(y)//10000)
    y, x = y[::step], x[::step]
    cell = max(4, int(min(h,w)/24))
    shape = ((h+cell-1)//cell, (w+cell-1)//cell)
    code = lambda y, x: y//cell*shape[1] + x//cell
    return y, x, code(y,x), shape, code(iy,ix), 11



def recover(raw, masks, fallback):
    """Correct supported temporal residuals. Return (uint8 video, edits).

    The boolean edit map marks actual RGB changes. It does not count all of
    them as newly visible: baseline denoising and low-change predictions
    are distinct from copying a visible observation.
    """
    if raw.ndim != 4 or raw.shape[-1] != 3 or raw.shape != fallback.shape:
        raise ValueError("raw and fallback must be identically shaped T,H,W,3")
    if raw.dtype != np.uint8 or fallback.dtype != np.uint8:
        raise ValueError("raw and fallback must be uint8")
    if masks.shape != raw.shape[:3]:
        raise ValueError("masks must have shape T,H,W")
    masks = masks.astype(bool)
    n, h, w = masks.shape
    out = fallback.copy()
    used = np.zeros_like(masks)
    if n < 3 or min(h, w) < 16 or not masks.any():
        return out, used
    mats, reject = _track(raw, masks, fallback)
    movement = np.abs(raw.astype(np.int16)-fallback).mean(axis=3, dtype=np.float32)
    # Observed raw pixels changed by the model can contain shadows or
    # reflections. They cannot be used for direct source retrieval.
    unsafe = reject | (movement > 12)
    uncertain_output = movement > 6
    # A lone disagreement on a chromatic boundary may be compression noise,
    # not an object. Require locally supported evidence of an edit.
    footprint = uniform_filter(movement, (1,5,5), mode="nearest")
    anchors = set(np.linspace(0, n-1, min(n, 17), dtype=int))
    for t, m in enumerate(mats):
        if m is None or not masks[t].any():
            continue
        y, x = np.where(masks[t])
        xy = np.stack((y, x))
        grid = _grid(~unsafe[t], y, x)
        other = sorted(anchors | {t-4, t-2, t-1, t+1, t+2, t+4})
        rgb, vis, observed, conf, dist, predictions = [], [], [], [], [], []
        inv = np.linalg.inv(m)
        light_risk = []
        for s in other:
            if s == t or s < 0 or s >= n or mats[s] is None:
                continue
            M = mats[s] @ inv
            agreement, risk = _support(raw[t], raw[s], unsafe[s], M, grid)
            light_risk.append(risk)
            # Neighbors with coherent appearance changes are poor witnesses.
            # Temporal bilateral denoising stays separate from raw evidence.
            # A changing light may still allow near frames to denoise each other.
            transfer = agreement*np.clip((.055-risk)/.04,0.,1.)
            sy, sx = M[:2, :2] @ xy + M[:2, 2, None]
            idx = _interior(sy, sx, h, w)
            if not len(idx):
                continue
            # Sample aligned predictions and reliability first. The low-change
            # channel gives additional weight to *model outputs*, not observed
            # RGB, where the eraser already chose to keep the input appearance.
            f = np.zeros((len(y), 3), np.float32)
            f[idx] = _sample(fallback[s], sy[idx], sx[idx])
            c = np.zeros(len(y), np.float32)
            c[idx] = agreement[idx]
            low = idx[_clean(sy[idx], sx[idx], uncertain_output[s])]
            trusted = np.zeros(len(y), np.float32)
            trusted[low] = transfer[low]
            # All four raw interpolation taps must be clear and visible.
            ok = idx[_clean(sy[idx], sx[idx], unsafe[s])]
            v = np.zeros(len(y), np.float32)
            v[ok] = transfer[ok]
            a = np.zeros_like(f)
            a[ok] = _sample(raw[s], sy[ok], sx[ok])
            rgb.append(f)
            observed.append(a)
            conf.append(c)
            vis.append(v)
            dist.append(abs(s-t))
            predictions.append(trusted)
        if len(rgb) < 2:
            continue
        rgb, vis, observed, conf, predictions = map(
            np.stack, (rgb, vis, observed, conf, predictions))
        visible = ((vis > .2).sum(axis=0) >= 2) & (vis.sum(axis=0) >= 1)
        # No disocclusion in this edit: do not trust a consensus of generated
        # guesses. Keep the whole current observation intact in that case.
        if not np.any(visible):
            continue
        base = fallback[t,y,x].astype(np.float32)
        center, spread, avail = _robust_center(observed, vis)
        prior, noise, q = _robust_center(rgb, conf)
        kept, variation, support = _robust_center(rgb, predictions)
        changed = ((movement[t,y,x] > 8) & ((footprint[t,y,x]>12) | (movement[t,y,x]>24)))
        # Short-range bilateral temporal smoothing of the baseline can reduce
        # flicker where direct source retrieval is not locally available.
        lag = np.asarray(dist, dtype=np.float32)[:,None]
        diff = np.abs(rgb-base[None]).mean(axis=2)
        nearby = conf * np.exp(-lag/6.)/(1.+(diff/16.)**2)
        denoise, _, nn = _robust_center(rgb, nearby)
        stable = changed * np.clip(nn/1.5,0,1)
        # A source disagreeing with a stable series of independently erased
        # frames can still be a shadow, especially when support is sparse.
        before = np.abs(prior-base).mean(axis=1)
        def veto(candidate, evidence):
            after = np.abs(prior-candidate).mean(axis=1)
            doubtful = (after > before+10) & (noise < 8) & (evidence < q*.35)
            return np.where(doubtful, .15, 1.)
        v = (visible & changed) * np.clip(avail/2.,0,1) * np.clip((20-spread)/12,0,1)
        v *= veto(center, avail)
        k = (support >= 2) * changed * np.clip(support/3.,0,1) * np.clip((12-variation)/8,0,1)
        k *= veto(kept, support)
        # Predict the residual in order of trust. The raw visible channel
        # goes last, so a strongly supported donor wins over model outputs.
        prior_smooth = base + (.6*stable)[:,None]*(denoise-base)
        pred = prior_smooth.copy()
        pred += k[:,None]*(kept-pred)
        pred += v[:,None]*(center-pred)
        # Widespread unmodelled lighting changes also invalidate indirect
        # predictions from essentially the same source pool. Keep a
        # temporally coherent fallback instead of deciding per bright pixel.
        illumination = np.clip((.065-np.median(light_risk))/.05,0.,1.)
        # A target estimate corroborated by aligned predictions is not a
        # high-confidence residual. Avoid unnecessarily softening good edges.
        unchanged = (conf*(diff<6.)).sum(axis=0)/np.maximum(q,1.)
        credible = np.clip((.95-unchanged)/.45,0.,1.)
        # In texture-rich locations, temporal interpolation can produce
        # a false residual even when the target is correct. Pool signed
        # color differences over the local hole, not over other objects.
        def pool(values):
            buf = np.zeros((h,w), np.float32)
            buf[y,x] = values
            return uniform_filter(buf, size=7, mode="constant")[y,x]
        n_pix = np.maximum(pool(1.),1./49)
        residual = prior-base
        coherent = sum(np.abs(pool(residual[:,j])) for j in range(3))/(3*n_pix)
        activity = pool(before)/n_pix
        signal = np.clip((coherent-1.)/4.,0.,1.)
        signal = np.maximum(signal,np.clip((activity-6)/10,0.,1.))
        # Pointwise agreement and neighborhood support must jointly reject
        # a correction. Keep a trusted visible detail when either is strong.
        supported = np.maximum(credible,signal)
        weight = (.10+.90*supported)*illumination
        pred = prior_smooth + weight[:,None]*(pred-prior_smooth)
        pred = base + np.clip((.25+.75*signal)*1.5,0.,1.)[:,None]*(pred-base)
        out[t,y,x] = np.clip(np.rint(pred),0,255).astype(np.uint8)
        used[t,y,x] = np.any(out[t,y,x]!=base,axis=1)
    return out, used
