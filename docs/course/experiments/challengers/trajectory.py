"""Camera-cycle checked robust scene estimates for Video-OSOR composites.

No reference, segment ID, donor search, or GT-dependent dispatch. The input
RGB is used for motion and a no-op guard only. The radiance estimate is formed
from the provided (unedited by us) baseline outputs, never the sensor frames.
"""
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from aligned_background import _features, _fit, _sample
from visible_background import _phase, _translation


def _warp(y, x, mat, shape):
    h, w = shape
    sy = mat[0, 0] * y + mat[0, 1] * x + mat[0, 2]
    sx = mat[1, 0] * y + mat[1, 1] * x + mat[1, 2]
    ok = (sy >= 0) & (sy < h-1) & (sx >= 0) & (sx < w-1)
    return ok, sy, sx


def _matrix(model, shape):
    h, w = shape
    mat = np.eye(3)
    mat[:2, :2] += model[1:].T / np.array([h, w])[None, :]
    mat[:2, 2] = model[0] - .5 * (model[1] + model[2])
    return mat


def _align(frames, masks):
    # One affine camera per frame relative to the middle of the shot.
    n, h, w = masks.shape
    pad = max(2, round(min(h, w)/90))
    exc = maximum_filter(masks, size=(1, 2*pad+1, 2*pad+1))
    padded = maximum_filter(exc, size=(1, 7, 7))
    ft = [_features(f, r) for f, r in zip(frames, padded)]
    spectra = [_phase(f, r) for f, r in zip(frames, exc)]
    def estimate(i, j):
        shift = _translation(spectra[i], spectra[j], (h, w))
        if shift is None:
            return None
        mat = _fit(ft[i], ft[j], exc[j], shift)
        if mat is None:
            return None
        mat = _matrix(mat, (h, w))
        # Registration confidence on distributed visible features.
        _, y, x = ft[i][-1]
        ok, sy, sx = _warp(y, x, mat, (h, w))
        sel = np.flatnonzero(ok)
        sy, sx = sy[sel], sx[sel]
        valid = ~exc[j, sy.astype(int), sx.astype(int)]
        if valid.sum() < max(96, .24*len(y)):
            return None
        rgb0 = frames[i, y[sel[valid]], x[sel[valid]]]
        rgb1 = _sample(frames[j], sy[valid], sx[valid])
        delta = np.abs(rgb0-rgb1).mean(1)
        if np.mean(delta > 28) > .15 or np.median(delta) > 9:
            return None
        return mat
    T = np.repeat(np.eye(3)[None], n, 0)
    ok = np.zeros(n, bool)
    direct = np.zeros(n, bool)
    mid = n//2
    ok[mid] = True
    for j in sorted(range(n), key=lambda i: abs(i-mid)):
        if j == mid:
            continue
        candidate = estimate(mid, j)
        direct[j] = candidate is not None
        if candidate is None:
            # Fallback through exactly one intermediate frame; no unbounded drift.
            k = (j+mid)//2
            if k not in (mid,j) and ok[k] and direct[k]:
                candidate = estimate(k, j)
                if candidate is not None:
                    candidate = candidate @ T[k]
        if candidate is not None:
            T[j] = candidate
            ok[j] = True
    original = T.copy()
    votes = [[] for _ in range(n)]
    links = np.zeros(n-1, bool)
    # Fit every edge i -> i+1 from the two images. This repeats one
    # direct fit next to the anchor, so it is not an independent label.
    for j in range(1, n):
        i = j-1
        pair = estimate(i,j)
        if pair is None:
            continue
        links[i] = True
        if ok[i]:
            votes[j].append(pair @ T[i])
        if ok[j]:
            votes[i].append(np.linalg.inv(pair) @ T[j])
    # Compare displacement at center and inset corners, not matrix entries.
    radius = max(1.,min(h,w)/256.)
    yy,xx = np.meshgrid([.1*h,.5*h,.9*h],[.1*w,.5*w,.9*w])
    pts = np.stack([yy.ravel(),xx.ravel(),np.ones(9)])
    def distance(a,b):
        residual = ((a-b) @ pts)[:2]
        return np.sqrt(np.mean((residual**2).sum(0)))
    accepted = np.zeros(n,bool)
    for j, proposals in enumerate(votes):
        if not proposals:
            continue
        if ok[j] and min(distance(original[j],p) for p in proposals) <= radius:
            accepted[j] = True
        elif len(proposals)==2 and distance(*proposals) <= radius:
            # Left and right proposals agree: no interpolation
            # through time. Each has its own measured motion to the target.
            T[j] = (proposals[0]+proposals[1])*.5
            accepted[j] = True
    # Do not mix disconnected runs across cuts; only the component of
    # the reference frame has a common system of coordinates.
    start = max([i+1 for i in range(mid) if not links[i]] or [0])
    end = min([i+1 for i in range(mid,n-1) if not links[i]] or [n])
    accepted[:start] = False
    accepted[end:] = False
    return T, accepted, exc


def _consensus(rgb, confidence, observed):
    # All computations are independent for each scene location. No temporal
    # recursion, no best source chosen. A bounded M-estimator suppresses a
    # few severe inpainting misses and structural changes in the background.
    def mean(q):
        return np.einsum("spc,sp->pc", rgb, q) / np.maximum(q.sum(0)[:, None], 1e-5)
    center = mean(confidence)
    for threshold in (32, 16, 8):
        err = np.abs(rgb-center[None]).mean(2)
        weights = confidence / (1 + (err/threshold)**2)
        center = mean(weights)
    err = np.abs(rgb-center[None]).mean(2)
    agree = (observed & (err < 14)).sum(0)
    visible = observed.sum(0)
    fraction = agree / np.maximum(visible, 1)
    support = np.clip((agree-1)/3, 0, 1)
    consistency = np.clip((fraction - .3) / .45, 0, 1)
    reliability = (support * consistency).astype(np.float32)
    return center, reliability


def stabilize(overlay, mask, baseline):
    """Return stabilized baseline RGB and an exact map of modified pixels.

    Parameters: uint8 input RGB [T,H,W,3], binary mask [T,H,W] (nonzero
    means erase), and uint8 precomputed output RGB [T,H,W,3]. Inputs are
    never mutated. For short, mostly rigid clips without cuts. Noncausal.
    """
    frames, masks = overlay, mask
    if (frames.ndim != 4 or frames.shape != baseline.shape or
        frames.shape[-1] != 3 or frames.shape[:3] != masks.shape):
        raise ValueError("Expected matching [time,height,width,3] clips and [time,height,width] mask")
    if frames.dtype != np.uint8 or baseline.dtype != np.uint8:
        raise ValueError("Input clips must contain uint8 RGB values")
    masks = masks.astype(bool, copy=False)
    n, h, w = masks.shape
    out = baseline.copy()
    if n < 3 or min(h,w) < 16 or not masks.any():
        return out, np.zeros_like(masks)
    T, ok, exc = _align(frames, masks)

    aligned = np.flatnonzero(ok)
    idx = np.unique(np.rint(np.linspace(0, len(aligned)-1, min(25,len(aligned)))).astype(int))
    shots = aligned[idx]
    if len(shots) < 3:
        return out, np.zeros_like(masks)
    # Counter interpolation softness using the inverse of the average
    # second-order error of linear interpolation: E[a(1-a)/2] = 1/12.
    # Never sharpen the final blend or the untouched background.
    def prefilter(frame):
        f = frame.astype(np.float32)
        lap = (np.roll(f,-1,0)+np.roll(f,1,0)+np.roll(f,-1,1)+np.roll(f,1,1)-4*f)
        lap[[0,-1],:,:] = lap[:,[0,-1],:] = 0
        return np.clip(f-lap/12,0,255)
    detail = [prefilter(baseline[j]) for j in shots]
    for t in aligned:
        y, x = np.where(masks[t])
        if not len(y):
            continue
        q = baseline[t,y,x].astype(np.float32)
        rgb = np.zeros((len(shots), len(y), 3), np.float32)
        confidence = np.zeros(rgb.shape[:2], np.float32)
        observed = np.zeros_like(confidence, bool)
        inv = np.linalg.inv(T[t])
        for k, j in enumerate(shots):
            valid, sy, sx = _warp(y, x, T[j] @ inv, (h,w))
            if not valid.any(): continue
            sy, sx = sy[valid], sx[valid]
            rgb[k,valid] = _sample(detail[k], sy, sx)
            covered = exc[j, np.rint(sy).astype(int), np.rint(sx).astype(int)]
            confidence[k,valid] = np.where(covered, .05, 1.)
            observed[k,valid] = ~covered
        center, reliability = _consensus(rgb, confidence, observed)
        # Preserve unedited low-difference pixels, e.g. a stable patch in
        # the input erroneously included by a noisy or dilated mask.
        residual = np.abs(frames[t].astype(np.float32)-baseline[t]).mean(2)
        no_edit = (residual[y,x] <= 12) & (uniform_filter(residual,size=5)[y,x] <= 12)
        a = (reliability * ~no_edit)[:, None]
        value = np.rint((1-a)*q + a*center)
        out[t,y,x] = np.clip(value, 0, 255).astype(np.uint8)
    return out, np.any(out != baseline, axis=3)

