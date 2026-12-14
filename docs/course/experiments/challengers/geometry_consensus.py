"""Two-estimator agreement guard (post hoc). No training or target-selection rules.

A estimates camera motion from masked visible texture and synthesizes a
robust average of aligned outputs. D uses independent multiscale motion
with an optional grid correction on raw visible observations. Cross-check
both registrations on a 5x5 neighborhood, then blend only where the color
suggestions agree. No reference image, filename or clip-specific switch.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter
import compositor as a
import donor_atlas as d


def _agreement(motion, pose, field, grid, shape, edit):
    """Reproject A's shared coordinates through D on each edited point."""
    h,w=shape
    pad=maximum_filter(edit,size=5)
    y,x=np.where(pad)
    points=np.stack((y,x,np.ones(len(x))))
    shared=np.linalg.solve(motion,points)
    reprojection=(pose @ shared)[:2]+grid.evaluate(field,shared)
    error=np.zeros(shape,np.float32)
    error[y,x]=np.linalg.norm(reprojection-points[:2],axis=0)
    local=maximum_filter(error,size=5)
    # Retain full fidelity up to a half pixel. Reject at two pixels.
    return np.clip((2.-local)/1.5,0,1)


def _merge(a_rgb,d_rgb,prior,geometry):
    first=a_rgb.astype(np.float32)
    second=d_rgb.astype(np.float32)
    base=prior.astype(np.float32)
    x=np.abs(first-base).mean(axis=-1)
    y=np.abs(second-base).mean(axis=-1)
    discrepancy=np.abs(first-second).mean(axis=-1)
    # Allow slight chroma noise and tolerate proportionally larger differences
    # on strong, *mutually* supported changes. Redescending weight makes a
    # large unilateral departure revert exactly to the original prediction.
    tolerance=12.+.5*np.minimum(x,y)
    trust=np.maximum(0,1-(discrepancy/tolerance)**2)**2
    blend=geometry*trust
    proposal=.5*(first+second)
    return np.rint(base+blend[:,None]*(proposal-base)).clip(0,255).astype(np.uint8)


def recover(frames, masks, fallback):
    """T,H,W,3 uint8 in; stabilized uint8 and Boolean changed mask out."""
    masks=masks!=0
    a_out,_=a.stabilize(frames,masks,fallback)
    n,h,w=masks.shape
    out=fallback.copy()
    if n<3 or min(h,w)<16 or not masks.any():
        return out,np.zeros_like(masks)
    poses_a,valid_a,_=a._align(frames,masks)
    bad=d._untrusted_donors(frames,masks,fallback)
    poses_d,quality,fields,model=d._pose(frames,maximum_filter(bad,size=(1,7,7)))
    use=np.flatnonzero(quality>=.5)
    coords=d._atlas_coords(poses_d,use,masks,fields,model)
    if coords is None or len(use)<3:
        return out,np.zeros_like(masks)
    queries,grid,pts=coords
    atlas=d._build(frames,bad,poses_d,use,grid,pts,fields,model)
    d_out,_=d._project(atlas,queries,masks,fallback)
    for t in use:
        if not valid_a[t] or not masks[t].any():
            continue
        m=masks[t]
        check=_agreement(poses_a[t],poses_d[t],fields[t],model,(h,w),m)
        out[t,m]=_merge(a_out[t,m],d_out[t,m],fallback[t,m],check[m])
    return out,np.any(out!=fallback,axis=-1)
