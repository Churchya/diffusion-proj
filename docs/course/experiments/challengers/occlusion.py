"""Cycle-checked visibility trajectories for training-free video repair.

Operate on short contiguous clips. Fit the camera only on visible pixels in
both directions, project across anchors, and keep track of which samples
were ever actually seen. Reject locally inconsistent or occluded samples.
No generated output (or reference) enters motion estimation or the donor pool.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from aligned_background import _features, _fit, _sample
from visible_background import _expand, _phase, _translation


def _affine(model, shape):
    """Turn the centred displacement basis into a y,x homogeneous transform."""
    h, w = shape
    a = np.eye(3)
    a[:2, :2] += (model[1:] / np.array([[h], [w]])).T
    a[:2, 2] = model[0] - 0.5 * (model[1] + model[2])
    if (np.max(np.abs(a[:2,:2] - np.eye(2))) * max(h, w) < .09
            and np.max(np.abs(a[:2, 2] - np.rint(a[:2, 2]))) < .07):
        a[:2, :2] = np.eye(2)
        a[:2, 2] = np.rint(a[:2, 2])
    return a


def _map(a, y, x):
    return a[0, 0]*y + a[0, 1]*x + a[0, 2], a[1, 0]*y + a[1, 1]*x + a[1, 2]


def _valid(unsafe, y, x):
    h, w = unsafe.shape
    loc = np.flatnonzero((y >= 0) & (x >= 0) & (y < h-1) & (x < w-1))
    iy = y[loc].astype(int)
    ix = x[loc].astype(int)
    return loc[~(unsafe[iy, ix] | unsafe[iy+1, ix] | unsafe[iy, ix+1] | unsafe[iy+1, ix+1])]


def _support(rgb, other, hidden, reject, a):
    """Validate on unmasked, held-out-from-hole texture rather than fallback."""
    y, x = np.nonzero(~hidden)
    k = max(1, len(x)//3000)
    y, x = y[::k], x[::k]
    sy, sx = _map(a, y, x)
    ids = _valid(reject, sy, sx)
    if len(ids) < max(96, len(y)//4):
        return False
    err = np.abs(rgb[y[ids],x[ids]] - _sample(other, sy[ids], sx[ids])).mean(axis=1)
    return np.median(err) < 7 and (err > 20).mean() < .13


def _poses(frames, masks, reject):
    """Sparse registration graph; independent inverse fits expose bad cycles."""
    n,h,w = masks.shape
    hidden = [_expand(m, 6) for m in masks]
    features = [_features(f, m) for f,m in zip(frames, hidden)]
    phase = [_phase(f,m) for f,m in zip(frames,reject)]
    cy, cx = np.mgrid[.1:.91:.4, .1:.91:.4].reshape(2,-1)
    cy, cx = cy*h, cx*w
    def directed(t,s,shift):
        model = _fit(features[t], features[s], reject[s], shift)
        return _affine(model,(h,w)) if model is not None else None

    def edge(t,s):
        delta = _translation(phase[t],phase[s],(h,w))
        for d in [delta or (0,0)]:
            f = directed(t,s,d)
            if f is None:
                continue
            b = directed(s,t,(-d[0],-d[1]))
            if b is None:
                continue
            yy,xx = _map(b@f, cy, cx)
            residual = np.hypot(yy-cy,xx-cx)
            if float(np.median(residual)) > .75 or residual.max() > 2:
                continue
            if not _support(frames[t], frames[s], hidden[t], reject[s], f):
                continue
            # Keep the unsymmetrized reverse fit for the cycle test below.
            return f,b
        return None

    anchor = n//2
    to_ref, from_ref = [None]*n, [None]*n
    to_ref[anchor] = from_ref[anchor] = np.eye(3)
    # Chains are a backup for large pan or scale changes, not recursive image warps.
    for side in (-1,1):
        for t in range(anchor+side, n if side>0 else -1, side):
            for u in dict.fromkeys([anchor, t-side*min(8,abs(anchor-t)), t-side]):
                if to_ref[u] is None:
                    continue
                pair = edge(t,u)
                if pair is not None:
                    f,b = pair
                    to_ref[t],from_ref[t] = to_ref[u] @ f, b @ from_ref[u]
                    break
    return to_ref,from_ref


def _vote(samples, weights):
    """Robust weighted averaging about the component-wise median."""
    valid = weights > 0
    n = valid.sum(axis=0)
    good = np.flatnonzero(n >= 2)
    if not len(good):
        return good, np.empty((0, 3)), np.empty(0, dtype=bool)
    obs = samples[:,good].astype(np.float32)
    w = weights[:,good]
    pos = w > 0
    # Deterministic median over valid observations; no imputed background.
    obs[~pos] = 999.
    half = (n[good]-1)//2
    med = np.sort(obs, axis=0)[half, np.arange(len(half))]
    dist = np.abs(obs-med).max(axis=2)
    close = dist <= 16
    agree = close.sum(axis=0)
    ok = (agree >= 2) & (agree*2 > n[good]) & ((w*close).sum(axis=0)>1.2)
    w = w * close / (1+(dist/10.)**2)
    sums = np.maximum(w.sum(axis=0),1e-6)
    mean = np.einsum('knc,kn->nc',obs, w, optimize=False)/sums[:,None]
    perfect = np.all((dist == 0) | ~pos, axis=0) & (n[good] >= 3)
    return good[ok], mean[ok], perfect[ok]


def _estimate(frames,masks,baseline,effects=None):
    n,h,w = masks.shape
    out = baseline.copy()
    used = np.zeros_like(masks, dtype=bool)
    if n<3 or not masks.any() or min(h,w)<16:
        return out,used
    margin = max(2, round(min(h,w)/128))
    omit = masks if effects is None else (masks|effects)
    reject = [_expand(m,margin) for m in omit]
    near = [_expand(m,margin+4) for m in omit]
    # Bilinear interpolation loses high frequencies, especially at half-pixel
    # offsets. Only sharpen interior donor data, away from mask boundaries.
    high = []
    for f,unsafe in zip(frames,near):
        img = f.astype(np.float32)
        hp = img - gaussian_filter(img, sigma=(.85,.85,0), truncate=2.5)
        hp[unsafe] = 0
        high.append(np.clip(hp,-20,20))

    to_ref, from_ref = _poses(frames,omit,reject)
    # Equally spaced candidate frames; samples always come
    # from the original frame, never an already filled hole.
    support = np.unique(np.linspace(0,n-1,min(27,n)).round().astype(int))
    for t,frame in enumerate(frames):
        y,x = np.where(masks[t])
        if not len(y) or to_ref[t] is None:
            continue
        donors = [s for s in support if s!=t and to_ref[s] is not None]
        cols = np.zeros((len(donors),len(y),3), dtype=np.uint8)
        weights = np.zeros((len(donors),len(y)),dtype=np.float32)
        for k,s in enumerate(donors):
            f = from_ref[s] @ to_ref[t]
            b = from_ref[t] @ to_ref[s]
            # Symmetric pose avoids a directional interpolation offset. Evaluate
            # the full, independent forward/backward cycle *before* averaging.
            fy,fx = _map(f,y,x)
            sample_pose = .5 * (f + np.linalg.inv(b))
            sy,sx = _map(sample_pose,y,x)
            ids = _valid(reject[s],sy,sx)
            if not len(ids):
                continue
            ry, rx = _map(b,fy[ids],fx[ids])
            cyc = np.hypot(ry-y[ids],rx-x[ids])
            keep = cyc < .9
            ids = ids[keep]
            if not len(ids):
                continue
            dist = near[s][np.rint(sy[ids]).astype(int), np.rint(sx[ids]).astype(int)]
            fy_frac = sy[ids] - np.floor(sy[ids])
            fx_frac = sx[ids] - np.floor(sx[ids])
            attenuation = 2*(fy_frac*(1-fy_frac)+fx_frac*(1-fx_frac))
            weights[k,ids] = (np.where(dist,.4,1.) / (1 + (cyc[keep]/.5)**2)
                              / (1 + .45*attenuation))
            color = _sample(frames[s],sy[ids],sx[ids])
            detail = _sample(high[s],sy[ids],sx[ids])
            cols[k,ids] = np.rint(color + .38*attenuation[:,None]*detail).clip(0,255)
        ids,val,perfect = _vote(cols,weights)
        # A small disagreement may be mere compression noise. Blend softly for
        # weak edits, while keeping edge/ghost repairs near full strength.
        base = baseline[t,y[ids],x[ids]].astype(np.float32)
        strength = np.abs(val-base).mean(axis=1)
        alpha = .60 + .40*strength**2/(strength**2+7**2)
        # Do not reintroduce error when multiple observations agree exactly.
        alpha[perfect] = 1.
        out[t,y[ids],x[ids]] = np.rint(base+alpha[:,None]*(val-base)).clip(0,255).astype(np.uint8)
        used[t,y[ids],x[ids]] = True
    return out,used


def recover_occlusion(overlay,mask,baseline):
    """Return repaired uint8 RGB [T,H,W,3] and donor use mask [T,H,W]."""
    if overlay.shape!=baseline.shape or overlay.ndim!=4 or overlay.shape[-1]!=3:
        raise ValueError("overlay and baseline must have matching THW3 shapes")
    if overlay.dtype!=np.uint8 or baseline.dtype!=np.uint8:
        raise ValueError("expected uint8 image sequences")
    if mask.shape!=overlay.shape[:3]:
        raise ValueError("mask must match the frames")
    return _estimate(overlay,np.asarray(mask,dtype=bool),baseline)

