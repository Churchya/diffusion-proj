"""Cross-checked, illumination-aware, training-free observation transfer.

A vote among apparent background samples is unsafe under moving cast shadows
or exposure changes. Each sample has two obligations before reuse:
 * At that location, the unmasked observation and its object-removed version
   should agree. A large change suggests a secondary effect (e.g. shadow).
 * The geometric transfer must reconstruct the local visible context in the
   destination, not only the entire image on average. Fit a spatial gain
   field on half of the context probes and test against the other half.
Only measured, unmasked source RGB enters the vote. The initial removal
is used as a witness and fallback, not as background evidence for a vote.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from aligned_background import _sample
from occlusion import _map, _valid, _poses, _vote
from visible_background import _expand


def _layer_gap(frame, estimate, mask):
    # Separate inside and outside support so that masked colors cannot
    # contaminate the donor test. Average over a small patch for codec noise.
    d = np.abs(frame.astype(np.float32)-estimate).mean(axis=-1)
    inside = uniform_filter(mask.astype(np.float32), size=5)
    change = uniform_filter(d*mask, size=5) / np.maximum(inside,.01)
    exterior = uniform_filter(d*(~mask), size=5) / np.maximum(1-inside,.01)
    return np.where(mask,change,exterior).clip(0,255)


def _whiten(frames,masks,baseline,gaps):
    """Estimate geometry using local contrast instead of moving brightness."""
    out=np.empty_like(frames)
    for i,(source,mask,fill,gap) in enumerate(zip(frames,masks,baseline,gaps)):
        g = np.minimum(gap/12.,1.)[...,None]
        # Use the restored layer only for *unmasked registration*, not filling.
        lum = (source*(1-g)+fill*g).mean(axis=2)
        support = (~mask).astype(np.float32)
        local = gaussian_filter(lum*support,5.)
        local /= np.maximum(gaussian_filter(support,5.),.05)
        gray = ((lum-local) * np.minimum(2.,160./(local+32.))+128.)
        gray[mask]=128.
        out[i] = np.rint(gray).clip(0,255).astype(np.uint8)[...,None]
    return out


def _contexts(frame, forbidden, y, x):
    """A lattice of exposed context only; split probes into fit and check."""
    h, w = forbidden.shape
    cell = max(4, round(min(h,w)/32))
    stride = max(2, cell//2)
    gy, gx = np.mgrid[stride//2:h:stride,stride//2:w:stride]
    keep = ~forbidden[gy,gx]
    gy, gx = gy[keep],gx[keep]
    lattice = ((h+cell-1)//cell, (w+cell-1)//cell)
    bins = gy//cell*lattice[1]+gx//cell
    calibrate = ((gy//stride+gx//stride)%2==0)
    return (gy,gx,frame[gy,gx],bins,lattice,y,x,cell,calibrate)


def _witness(context, src, avoid, pose):
    """Fit a local illumination field in log-intensity with cross-validation.

    Fit using only unmasked pairs of the estimated layers. Test against
    disjoint unmasked pairs. A non-uniform illumination change is accepted
    only when the field generalizes to neighboring witnesses. It never reads
    an estimate *inside* the masks to infer the correction.
    """
    y,x,rgb,bins,shape,edit_y,edit_x,cell,calibrate = context
    sy,sx = _map(pose,y,x)
    valid = _valid(avoid,sy,sx)
    if valid.size < 32:
        return None
    color = _sample(src,sy[valid],sx[valid])
    target = rgb[valid].astype(np.float32)
    ratio = np.log((16.+target.mean(axis=1))/(16.+color.mean(axis=1)))
    fit = calibrate[valid]
    check = ~fit

    def pool(values):
        grid = np.bincount(bins[valid],weights=values,minlength=shape[0]*shape[1])
        grid = grid.reshape(shape).astype(np.float64)
        return uniform_filter(grid,size=9,mode='constant')*81

    # Local planar regression using smoothed sufficient statistics. Cauchy
    # weights constrain isolated intensity outliers. Ridge prevents fitting
    # spurious slopes when all support lies on one side of the hole.
    w = fit/(1.+(ratio/.35)**2)**2
    xf,yf = x[valid]/cell,y[valid]/cell
    n = np.maximum(pool(w),1.)
    mx,my,mz = (pool(w*v)/n for v in (xf,yf,ratio))
    xx = pool(w*xf*xf)/n-mx**2+.12
    yy = pool(w*yf*yf)/n-my**2+.12
    xy = pool(w*xf*yf)/n-mx*my
    xz = pool(w*xf*ratio)/n-mx*mz
    yz = pool(w*yf*ratio)/n-my*mz
    det = np.maximum(xx*yy-xy**2,.01)
    a = np.clip((xz*yy-yz*xy)/det,-.08,.08)
    b = np.clip((yz*xx-xz*xy)/det,-.08,.08)
    def field(py,px):
        key = py//cell,px//cell
        value = mz[key]+a[key]*(px/cell-mx[key])+b[key]*(py/cell-my[key])
        return np.exp(value.clip(-.4,.4)).astype(np.float32)

    gain=field(y[valid],x[valid])
    residual = np.abs(target-((color+16.)*gain[:,None]-16.)).mean(axis=1)
    raw = np.abs(target-color).mean(axis=1)
    count = pool(check)
    # Require verified gain; ignore corrections smaller than codec error.
    accepts = pool(check*(np.minimum(32,raw)-np.minimum(32,residual))) > count
    corrected = accepts[y[valid]//cell,x[valid]//cell]
    d = np.where(corrected,residual,raw)
    mu = pool(check*np.minimum(32,d))/np.maximum(count,1.)
    tail = pool(check*(d > 20))/np.maximum(count,1.)
    confidence = 1./(1.+(mu/8.)**4 + (tail/.125)**2)
    idx=edit_y//cell,edit_x//cell
    q = np.where((n>=6)&(count>=6),confidence,0.)[idx]
    adjust = np.where(accepts[idx],field(edit_y,edit_x),1.)
    return q,adjust


def _evidence(frames, masks, baseline):
    n,h,w = masks.shape
    margin = max(2, round(min(h,w)/128))
    reject = [_expand(m,margin) for m in masks]
    near = [_expand(m,margin+4) for m in masks]
    gaps = [_layer_gap(f,b,m) for f,b,m in zip(frames,baseline,masks)]
    high = []
    for frame, boundary in zip(frames,near):
        f = frame.astype(np.float32)
        hp = f - gaussian_filter(f,sigma=(.85,.85,0),truncate=2.5)
        hp[boundary]=0
        high.append(hp.clip(-20.,20.))
    visible=_whiten(frames,masks,baseline,gaps)
    to_ref, from_ref = _poses(visible,masks,reject)
    del visible
    # Matched optical supports: do not classify subpixel interpolation
    # error as motion. Radius two fits wholly outside the expanded masks.
    probe = [gaussian_filter(b.astype(np.float32),(.85,.85,0),radius=(2,2,0)) for b in baseline]
    donors = np.unique(np.linspace(0,n-1,min(27,n)).round().astype(int))
    for t in range(n):
        y,x = np.where(masks[t])
        if not len(y) or to_ref[t] is None:
            continue
        context = _contexts(probe[t],reject[t],y,x)
        chosen = [s for s in donors if s!=t and to_ref[s] is not None]
        samples = np.zeros((len(chosen),len(y),3),np.uint8)
        w = np.zeros((len(chosen),len(y)),np.float32)
        support = np.zeros_like(w)
        for k,s in enumerate(chosen):
            forward=from_ref[s] @ to_ref[t]
            backward=from_ref[t] @ to_ref[s]
            pose=.5*(forward+np.linalg.inv(backward))
            sy,sx=_map(pose,y,x)
            ids = _valid(reject[s],sy,sx)
            if not len(ids):
                continue
            support_pair = _witness(context,probe[s],reject[s],pose)
            if support_pair is None:
                continue
            q,adjust = support_pair
            fy,fx=_map(backward@forward,y[ids],x[ids])
            cyc=np.hypot(fy-y[ids],fx-x[ids])
            ry=np.rint(sy[ids]).astype(int)
            rx=np.rint(sx[ids]).astype(int)
            # A globally correct pose can still carry the wrong illumination.
            local = q[ids]/(1+(gaps[s][ry,rx]/10.)**4)
            ok = (cyc<.9)&(local>.15)
            if not ok.any():
                continue
            valid=ids[ok]
            close=near[s][ry[ok],rx[ok]]
            dy,dx=sy[valid],sx[valid]
            fy=dy-np.floor(dy)
            fx=dx-np.floor(dx)
            attenuation=2*(fy*(1-fy)+fx*(1-fx))
            quality = local[ok]
            w[k,valid] = (np.where(close,.4,1.) * quality
                          / (1+(cyc[ok]/.5)**2) / (1+.45*attenuation))
            support[k,valid] = quality
            color = _sample(frames[s],dy,dx)
            detail = _sample(high[s],dy,dx)
            samples[k,valid] = np.rint((color+16.+.38*attenuation[:,None]*detail)*adjust[valid,None]-16.).clip(0,255)
        ids, value, exact = _vote(samples,w)
        if not len(ids):
            continue
        # Incongruous votes cannot lend credibility to the chosen color.
        plausible=np.abs(samples[:,ids]-value).max(axis=-1)<=16.
        mass=w[:,ids]*plausible
        q=(mass*support[:,ids]).sum(axis=0)/np.maximum(1.e-6,mass.sum(axis=0))
        yield t,y[ids],x[ids],value,q,exact,gaps[t][y[ids],x[ids]]


def recover_witness(overlay, mask, baseline):
    """Return uint8 RGB and a boolean map of pixels using real observations.

    An uncertain mask can include already-unchanged background. Use input
    vs initial output disagreement only to protect that region, not to fill it.
    """
    if overlay.ndim!=4 or overlay.shape!=baseline.shape or overlay.shape[-1]!=3:
        raise ValueError("overlay and baseline must have matching THW3 shapes")
    if overlay.dtype!=np.uint8 or baseline.dtype!=np.uint8:
        raise ValueError("expected uint8 image sequences")
    if mask.shape!=overlay.shape[:3]:
        raise ValueError("mask must match the frames")
    mask=np.asarray(mask,dtype=bool)
    out=baseline.copy()
    used=np.zeros_like(mask)
    if mask.shape[0]<3 or not mask.any() or min(mask.shape[1:])<16:
        return out,used
    for t,y,x,rgb,q,exact,change in _evidence(overlay,mask,baseline):
        # Incomplete segmentation can include unedited regions. A conservative
        # prior is to preserve a strongly unchanged patch instead of overwriting.
        edited = np.clip((change-5.)/15.,0.,1.)
        confidence=np.clip((q-.20)/.65,0.,1.)*edited
        confidence[exact & (q>.99)&(edited==1.)]=1.
        accept=confidence>=.1
        y,x,rgb,confidence = y[accept],x[accept],rgb[accept],confidence[accept]
        base=baseline[t,y,x].astype(np.float32)
        out[t,y,x]=np.rint(base+confidence[:,None]*(rgb-base)).clip(0,255).astype(np.uint8)
        used[t,y,x]=True
    return out,used
