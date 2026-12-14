"""Cross-check isolated affine excursions in the current image's visible region.

When a center frame appears to jump and jump back, camera motion can still be
real. Compare the original fit to a neighboring-trajectory interpolation
on exactly the same visible samples in both adjacent frames. Only accept an
alternative corroborated by *both* neighbors. Never update in-place or smooth
the whole path. Development-only; no changes to frozen research candidates.
"""
import numpy as np
from guarded_residual import _clean, _interior, _sample


def _side(raw, safe, t, s, p, q, xy):
    src = raw[s]
    target = raw[t,xy[0],xy[1]]
    valid = np.ones(xy.shape[1], bool)
    diffs = []
    for trans in (p,q):
        sy, sx = trans[:2,:2] @ xy + trans[:2,2,None]
        ids = _interior(sy, sx, *src.shape[:2])
        ids = ids[_clean(sy[ids], sx[ids], ~safe[s])]
        ok = np.zeros_like(valid)
        ok[ids] = True
        valid &= ok
        error = np.zeros(valid.shape,dtype=np.float32)
        error[ids] = np.abs(_sample(src,sy[ids],sx[ids])-target[ids]).mean(1)
        diffs.append(np.minimum(error,32.))
    if valid.sum() < 128 or valid.mean() < .5:
        return None
    old, new = [e[valid].mean() for e in diffs]
    return dict(valid=int(valid.sum()),old=float(old),new=float(new),
                accept=bool(old-new >= 1. and new < .75*old))


def repair(raw, unsafe, mats, diagnostics=None):
    n,h,w=unsafe.shape
    points=np.mgrid[.1:.91:.4,.1:.91:.4].reshape(2,-1)*np.array([[h],[w]])
    safe=~unsafe
    out=list(mats)
    for t in range(1,n-1):
        left,orig,right=mats[t-1:t+2]
        if any(x is None for x in [left,orig,right]):
            continue
        alt=.5*(left+right)
        if not .65 < np.linalg.det(alt[:2,:2]) < 1.5:
            continue
        d=orig-alt
        gap=np.linalg.norm(d[:2,:2] @ points + d[:2,2,None],axis=0)
        if np.max(gap)<1.:
            continue
        coords=np.stack(np.where(safe[t]))
        coords=coords[:,::max(1,coords.shape[1]//10000)]
        pairs=[]
        for s in [t-1,t+1]:
            p,q=[mats[s] @ np.linalg.inv(x) for x in (orig,alt)]
            pairs.append(_side(raw,safe,t,s,p,q,coords))
        ok=all(v is not None and v['accept'] for v in pairs)
        if ok:
            out[t]=alt
        if diagnostics is not None:
            diagnostics.append(dict(t=t,gap=float(np.max(gap)),pairs=pairs,accept=bool(ok)))
    return out
