"""Exploratory cross-checked photometry for camera-aligned Video-OSOR clips.

The input RGB is used for camera estimation and protecting unedited pixels.
All values projected into the hole come from generated outputs only.
No clean references, filenames, scene IDs or benchmark labels are inputs.
"""
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter, gaussian_filter, distance_transform_edt
from trajectory import _align, _warp, _sample, _consensus


def _band(edit, blocked):
    width = max(10, min(edit.shape)//10)
    y,x = np.where(maximum_filter(edit,size=2*width+1) & ~blocked)
    stride = max(1, len(y)//1024)
    return y[::stride], x[::stride]


def _pair(target, source, block, coords, M):
    """Measure log-luminance change in visible, registered context only."""
    y,x = coords
    keep,sy,sx = _warp(y,x,M,block.shape)
    sel = np.flatnonzero(keep)
    iy,ix = sy[sel].astype(int),sx[sel].astype(int)
    free = ~(block[iy,ix]|block[iy+1,ix]|block[iy,ix+1]|block[iy+1,ix+1])
    sel = sel[free]
    if len(sel) < max(32,len(y)//6):
        return None
    a=target[y[sel],x[sel]].astype(np.float32)
    b=_sample(source,sy[sel],sx[sel])
    return a,b


def _photometry(forward, backward):
    """Separate locally changing illumination from consistent exposure.

    Forward is measured around the destination hole; reverse around the
    source hole in the other image. They are spatially distinct regions.
    """
    if forward is None:
        return 1., 0.
    pairs=[forward] if backward is None else [forward,backward[::-1]]
    logs=[np.median(np.log((a.mean(1)+12)/(b.mean(1)+12))) for a,b in pairs]
    gain=1.
    if len(logs)==2 and abs(logs[0]-logs[1])<.045:
        g=np.clip(np.mean(logs),-.30,.30)
        if abs(g)>.015:
            gain=np.exp(g)
    def loss(g):
        err=[np.abs(a-((b+12)*g-12)).mean(1) for a,b in pairs]
        # A moving shadow can be much darker over part of the surround,
        # even with no shift at all in its median or the frame as a whole.
        costs=[max(np.minimum(e,36).mean()/9,(e>24).mean()/.12) for e in err]
        return max(costs)
    cost=loss(gain)
    if gain!=1.:
        plain=loss(1.)
        if cost>=plain:
            gain,cost=1.,plain
    quality=float(np.clip(2.-cost,0.,1.))
    return gain,quality


def _contour_risk(base, proposal, edit):
    """Detect a coherent tone shift bounded by a newly drawn silhouette."""
    b=base.astype(np.float32)
    p=proposal.astype(np.float32)
    residual=(p-b).mean(2)
    changed=(np.abs(residual)>3) & edit
    if changed.sum()<32:
        return False
    v=residual[changed]
    coherence=abs(v.sum())/max(1.,np.abs(v).sum())
    if coherence<.45 or abs(v.mean())<6:
        return False
    # Compare local jumps across the footprint, using the *same* pairs
    # for the baseline and the candidate. Interior detail does not count.
    original,extra=[],[]
    for ax in (0,1):
        boundary=np.diff(edit,axis=ax)
        if not boundary.any():
            continue
        old=np.abs(np.diff(b,axis=ax)[boundary]).mean(1)
        new=np.abs(np.diff(p,axis=ax)[boundary]).mean(1)
        original.append(old)
        extra.append(np.maximum(new-old,0))
    if not original:
        return False
    old=np.concatenate(original)
    added=np.concatenate(extra)
    return bool(added.mean()>max(3.,.4*old.mean()))


def _guard(base, candidate, edit):
    if not _contour_risk(base,candidate,edit):
        return candidate
    # If the low-frequency illumination appears inconsistent, transfer
    # only bounded local variation and taper it to zero at the boundary.
    diff=candidate.astype(np.float32)-base
    support=np.any(candidate!=base,axis=2) & edit
    weight=gaussian_filter(support.astype(np.float32),2.5)
    dc=gaussian_filter(diff,(2.5,2.5,0))/np.maximum(weight[:,:,None],.01)
    tapered=np.minimum(1.,distance_transform_edt(support)/4.)[:,:,None]
    result=base+np.clip(diff-dc,-20,20)*tapered
    return np.rint(np.clip(result,0,255)).astype(np.uint8)


def _prefilter(frame):
    f=frame.astype(np.float32)
    lap=np.roll(f,-1,0)+np.roll(f,1,0)+np.roll(f,-1,1)+np.roll(f,1,1)-4*f
    lap[[0,-1],:,:]=lap[:,[0,-1],:]=0
    return np.clip(f-lap/12,0,255)


def stabilize(overlay,mask,baseline):
    """Return constrained RGB output and its pixelwise change map.

    Args: two matching uint8 RGB clips [T,H,W,3], with a [T,H,W] binary
    mask in between. Only nonzero mask pixels may change. Inputs are
    immutable. The whole shot is needed; not a streaming estimator.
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
                continue
            fw=_pair(baseline[t],baseline[j],exc[j],bands[t],M)
            bw=_pair(baseline[j],baseline[t],exc[t],bands[j],T[t]@inv[j])
            gain,trust=_photometry(fw,bw)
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

