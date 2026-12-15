"""Frame-level temporal witness veto for a registered short-shot compositor.

Restore only when proposed changes depart from the reconstruction noise
measured on visible neighbouring texture. This is an offline confidence
check, not a detector of true image error. No mask labels, clip metadata,
references or scores enter the decision.
"""
import numpy as np
from scipy.ndimage import uniform_filter

from trajectory import _align, _warp, _sample, _consensus
from photometry import _band, _guard, _prefilter
from heldout import _pair, _photometry


def _sentinels(coords):
    """Rim pixels left out of both checkerboard exposure estimation folds.

    Background registration and the original coarse view quality check can
    still use visible surroundings. The reference target frame does not vote
    on its own held-out colours in the temporal prediction below.
    """
    y, x = coords
    rim = (y % 8 == 0) | (y % 8 == 7) | (x % 8 == 0) | (x % 8 == 7)
    idx = np.flatnonzero(rim)
    if len(idx) > 512:
        idx = idx[np.rint(np.linspace(0, len(idx)-1, 512)).astype(int)]
    return y[idx], x[idx]


def _observe(rgb, confidence, blocked, coords, matrix, detail, gain, trust):
    """Project only reliable, unmasked 2x2 bilinear footprints."""
    if trust < .5:
        return
    valid, sy, sx = _warp(*coords, matrix, blocked.shape)
    k = np.flatnonzero(valid)
    y, x = sy[k].astype(int), sx[k].astype(int)
    free = ~(blocked[y,x] | blocked[y+1,x] | blocked[y,x+1] | blocked[y+1,x+1])
    k = k[free]
    rgb[k] = np.clip((_sample(detail, sy[k], sx[k]) + 12) * gain - 12, 0., 255.)
    confidence[k] = trust


def _scale(base, y, x, delta):
    """Upper-decile change, in RGB units and relative to local texture."""
    h, w = base.shape[:2]
    current = base[y,x].astype(np.float32)
    stencil = base[np.maximum(0, y-1), x].astype(np.float32)
    stencil += base[np.minimum(h-1, y+1), x]
    stencil += base[y, np.maximum(0, x-1)]
    stencil += base[y, np.minimum(w-1, x+1)]
    lap = np.abs(current - .25*stencil).mean(1)
    raw = np.abs(delta).mean(1)
    return np.quantile(raw, .9), np.quantile(raw/(2.+lap), .9)


def _strength(base, proposed, edit, rim, rgb, conf):
    """Require evidence beyond both an absolute and a texture noise floor."""
    if len(rim[0]) < 32:
        return 0., 0
    center, reliability = _consensus(rgb, conf, conf >= .5)
    valid = reliability > 0.
    count = int(valid.sum())
    if count < 32:
        return 0., count
    y, x = rim[0][valid], rim[1][valid]
    error = np.rint(reliability[valid, None] * (center[valid]-base[y,x].astype(np.float32)))
    raw_noise, relative_noise = _scale(base, y, x, error)
    y, x = np.where(edit)
    change = proposed[y,x].astype(np.float32) - base[y,x]
    raw, relative = _scale(base, y, x, change)
    score = min(raw/max(1., raw_noise), relative/max(.25, relative_noise))
    return float(score), count


def _accept(score):
    """Clear evidence, or moderate evidence on two consecutive frames."""
    nearby = np.maximum(np.r_[0., score[:-1]], np.r_[score[1:], 0.])
    return (score > 2.) | ((score > 1.25) & (nearby > 1.25))


def stabilize(overlay, mask, baseline, *, diagnostics=None):
    """Return uint8 output and exact changed-pixel flags, never outside mask.

    Inputs are matching [T,H,W,3] RGB arrays and [T,H,W] supplied edit mask.
    Optional diagnostics is a mutable dict of per-frame counts and scores;
    none of its contents are consulted. Requires the complete shot.
    """
    if (overlay.ndim != 4 or overlay.shape != baseline.shape or overlay.shape[-1] != 3
            or overlay.shape[:3] != mask.shape):
        raise ValueError("Mismatched RGB clips or mask")
    if overlay.dtype != np.uint8 or baseline.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB clips")
    mask = mask.astype(bool, copy=False)
    n, h, w = mask.shape
    out = baseline.copy()
    scores = np.zeros(n, float)
    counts = np.zeros(n, int)
    if diagnostics is not None:
        diagnostics.update(strength=scores, witnesses=counts, accepted=np.zeros(n,bool))
    if n < 3 or min(h,w) < 16 or not mask.any():
        return out, np.zeros_like(mask)
    poses, valid_pose, exc = _align(overlay, mask)
    aligned = np.flatnonzero(valid_pose)
    if len(aligned) < 3:
        return out, np.zeros_like(mask)
    samples = np.linspace(0, len(aligned)-1, min(25, len(aligned)))
    shots = aligned[np.unique(np.rint(samples).astype(int))]
    bands = [_band(m, r) for m,r in zip(mask,exc)]
    inverse = np.linalg.inv(poses)
    details = [_prefilter(baseline[j]) for j in shots]
    for t in aligned:
        y, x = np.where(mask[t])
        if not len(y):
            continue
        original = baseline[t,y,x].astype(np.float32)
        rgb = np.zeros((len(shots),len(y),3),np.float32)
        confidence = np.zeros(rgb.shape[:2],np.float32)
        observed = np.zeros_like(confidence,bool)
        rim = _sentinels(bands[t])
        wrgb = np.zeros((len(shots),len(rim[0]),3),np.float32)
        wconf = np.zeros(wrgb.shape[:2],np.float32)
        measured = conflict = 0
        for k,j in enumerate(shots):
            matrix = poses[j] @ inverse[t]
            valid, sy, sx = _warp(y,x,matrix,(h,w))
            if not valid.any():
                continue
            fw = _pair(baseline[t],baseline[j],exc[j],bands[t],matrix)
            bw = _pair(baseline[j],baseline[t],exc[t],bands[j],poses[t]@inverse[j],reverse=True)
            gain, trust, _ = _photometry(fw,bw)
            if j != t:
                _observe(wrgb[k],wconf[k],exc[j],rim,matrix,details[k],gain,trust)
                if fw is not None:
                    measured += 1
                    conflict += int(trust < .5)
            if trust <= 0.:
                continue
            sy, sx = sy[valid], sx[valid]
            colour = _sample(details[k],sy,sx)
            rgb[k,valid] = np.clip((colour+12)*gain-12,0.,255.)
            covered = exc[j,np.rint(sy).astype(int),np.rint(sx).astype(int)]
            confidence[k,valid] = np.where(covered,.05,1.)*trust
            observed[k,valid] = ~covered & (trust >= .5)

        center, reliability = _consensus(rgb,confidence,observed)
        residual = np.abs(overlay[t].astype(np.float32)-baseline[t]).mean(2)
        no_edit = (residual[y,x] <= 12) & (uniform_filter(residual,size=5)[y,x] <= 12)
        alpha = (reliability * ~no_edit)[:,None]
        current = baseline[t].copy()
        current[y,x] = np.clip(np.rint((1-alpha)*original+alpha*center),0,255).astype(np.uint8)
        uncertain = measured < 2 or 4*conflict >= measured
        out[t] = _guard(baseline[t],current,mask[t]) if uncertain else current
        scores[t], counts[t] = _strength(baseline[t],out[t],mask[t],rim,wrgb,wconf)
    keep = _accept(scores)
    if diagnostics is not None:
        diagnostics["accepted"] = keep
    out[~keep] = baseline[~keep]
    return out, np.any(out != baseline, axis=3)
