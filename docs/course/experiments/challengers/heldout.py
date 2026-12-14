"""Spatial hold-out for exposure gains in the camera-aligned compositor.

This variant verifies a candidate exposure multiplier on distinct checkerboard
cells before applying it. No clean image, clip identifier or score is used.
"""
import numpy as np
from scipy.ndimage import uniform_filter

from trajectory import _align, _warp, _sample, _consensus
from photometry import _band, _guard, _prefilter


def _pair(target, source, block, coords, matrix, *, reverse=False):
    """Return ring observations in the destination frame's coordinates.

    Ignore a warped sample unless all four bilinear neighbours are visible.
    Reverse points start in the other frame; flip the RGB order and project
    their locations back so assignment to fit/test tiles stays consistent.
    """
    y, x = coords
    valid, sy, sx = _warp(y, x, matrix, block.shape)
    sel = np.flatnonzero(valid)
    iy, ix = sy[sel].astype(int), sx[sel].astype(int)
    visible = ~(block[iy,ix] | block[iy+1,ix] | block[iy,ix+1] | block[iy+1,ix+1])
    sel = sel[visible]
    if len(sel) < max(32, len(y)//6):
        return None
    a = target[y[sel], x[sel]].astype(np.float32)
    b = _sample(source, sy[sel], sx[sel])
    if reverse:
        return b, a, np.rint(sy[sel]).astype(int), np.rint(sx[sel]).astype(int)
    return a, b, y[sel], x[sel]


def _partition(ring):
    """Use tile interiors, leaving a two-pixel gap between the folds."""
    a, b, y, x = ring
    cell_y, cell_x = y//8, x//8
    inside = (y%8 > 0) & (y%8 < 7) & (x%8 > 0) & (x%8 < 7)
    odd = (cell_y+cell_x)%2 == 1
    tile = cell_y * (1+cell_x.max()) + cell_x
    parts = []
    for choose in (inside & ~odd, inside & odd):
        if np.count_nonzero(choose) < 32:
            return None
        bins, index = np.unique(tile[choose], return_inverse=True)
        if len(bins) < 4:
            return None
        parts.append((a[choose], b[choose], index))
    return parts


def _error(a, b, gain):
    return np.abs(a-((b+12)*gain-12)).mean(axis=1)


def _cost(pairs, gain):
    """Worst-ring cost from the original bidirectional light guard."""
    losses = []
    for a, b, *_ in pairs:
        e = _error(a, b, gain)
        losses.append(max(np.minimum(e,36).mean()/9, (e>24).mean()/.12))
    return max(losses)


def _beats_identity(held, gain):
    """Both predictions use exactly the same tested pixels and tile IDs."""
    a, b, tile = held
    delta = np.minimum(_error(a,b,1.),36) - np.minimum(_error(a,b,gain),36)
    if delta.mean() <= .5:
        return False
    wins = np.bincount(tile, weights=delta) > 0
    return 3*np.count_nonzero(wins) > 2*len(wins)


def _estimate(forward, backward):
    if backward is None:
        return 1., "no_reverse_overlap"
    parts = [_partition(forward), _partition(backward)]
    if any(p is None for p in parts):
        return 1., "insufficient_tiles"
    train, test = zip(*parts)
    logs = [np.median(np.log((a.mean(1)+12)/(b.mean(1)+12))) for a,b,_ in train]
    if abs(logs[0]-logs[1]) >= .045:
        return 1., "disagreement"
    log_gain = np.clip(np.mean(logs), -.30, .30)
    if abs(log_gain) <= .015:
        return 1., "neutral"
    gain = np.exp(log_gain)
    if _cost(train, gain) >= _cost(train, 1.):
        return 1., "rejected_fit"
    if not all(_beats_identity(ring, gain) for ring in test):
        return 1., "rejected_holdout"
    return gain, "accepted"


def _photometry(forward, backward):
    if forward is None:
        return 1., 0., "no_forward_overlap"
    pairs = [forward] if backward is None else [forward, backward]
    gain, reason = _estimate(forward, backward)
    loss = _cost(pairs, gain)
    if gain != 1.:
        plain = _cost(pairs, 1.)
        if loss >= plain:
            gain, loss, reason = 1., plain, "rejected_full"
    return gain, float(np.clip(2.-loss, 0., 1.)), reason


def _record(diagnostics, reason):
    if diagnostics is not None:
        diagnostics[reason] = diagnostics.get(reason, 0) + 1


def stabilize(overlay,mask,baseline,*,diagnostics=None):
    """Return constrained RGB output and its pixelwise change map.

    Args: two matching uint8 RGB clips [T,H,W,3], with a [T,H,W] binary
    mask in between. Only nonzero mask pixels may change. Inputs are
    immutable. The whole shot is needed; not a streaming estimator.
    Optional diagnostics counts one outcome per non-self target/view pair
    within the connected camera component. It does not affect predictions.
    """
    frames,masks=overlay,mask
    if (frames.ndim!=4 or frames.shape!=baseline.shape or frames.shape[-1]!=3
            or frames.shape[:3]!=masks.shape):
        raise ValueError("Mismatched RGB clips or mask")
    if frames.dtype!=np.uint8 or baseline.dtype!=np.uint8:
        raise ValueError("Expected uint8 RGB clips")
    masks=masks.astype(bool,copy=False)
    n,h,w=masks.shape
    out=baseline.copy()
    if n<3 or min(h,w)<16 or not masks.any():
        return out,np.zeros_like(masks)
    T,ok,exc=_align(frames,masks)
    aligned=np.flatnonzero(ok)
    if len(aligned)<3:
        return out,np.zeros_like(masks)
    shots=aligned[np.unique(np.rint(np.linspace(0,len(aligned)-1,min(25,len(aligned)))).astype(int))]
    bands=[_band(m,r) for m,r in zip(masks,exc)]
    inv=np.linalg.inv(T)
    detail=[_prefilter(baseline[j]) for j in shots]
    for t in aligned:
        y,x=np.where(masks[t])
        if not len(y):
            continue
        q=baseline[t,y,x].astype(np.float32)
        rgb=np.zeros((len(shots),len(y),3),np.float32)
        confidence=np.zeros(rgb.shape[:2],np.float32)
        observed=np.zeros_like(confidence,bool)
        measured=conflict=0
        for k,j in enumerate(shots):
            M=T[j]@inv[t]
            valid,sy,sx=_warp(y,x,M,(h,w))
            if not valid.any():
                if j != t:
                    _record(diagnostics, "no_warp_overlap")
                continue
            fw=_pair(baseline[t],baseline[j],exc[j],bands[t],M)
            bw=_pair(baseline[j],baseline[t],exc[t],bands[j],T[t]@inv[j],reverse=True)
            gain,trust,reason=_photometry(fw,bw)
            if j != t:
                _record(diagnostics, reason)
            if fw is not None and j!=t:
                measured+=1
                conflict+=int(trust<.5)
            if trust<=0.:
                continue
            sy,sx=sy[valid],sx[valid]
            colour=_sample(detail[k],sy,sx)
            rgb[k,valid]=np.clip((colour+12)*gain-12,0.,255.)
            covered=exc[j,np.rint(sy).astype(int),np.rint(sx).astype(int)]
            confidence[k,valid]=np.where(covered,.05,1.)*trust
            observed[k,valid]=~covered & (trust>=.5)
        center,reliability=_consensus(rgb,confidence,observed)
        residual=np.abs(frames[t].astype(np.float32)-baseline[t]).mean(2)
        no_edit=(residual[y,x]<=12) & (uniform_filter(residual,size=5)[y,x]<=12)
        a=(reliability*~no_edit)[:,None]
        current=baseline[t].copy()
        current[y,x]=np.clip(np.rint((1-a)*q+a*center),0,255).astype(np.uint8)
        # Use both conditions: a suspicious contour AND disagreement of
        # at least a quarter of the available registered context views.
        uncertain = measured<2 or 4*conflict>=measured
        out[t]=_guard(baseline[t],current,masks[t]) if uncertain else current
    return out,np.any(out!=baseline,axis=3)
