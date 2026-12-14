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
from scipy.ndimage import gaussian_filter, uniform_filter, map_coordinates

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


def _make_features(frame):
    im = frame[...,0].astype(np.float32)
    features=[]
    for sigma in (2.4,1.0):
        a=gaussian_filter(im,sigma,truncate=2.)
        gy,gx=np.gradient(a)
        features.append(np.stack([a,gy,gx],axis=2))
    return features


def _fit_tile(source, target, unsafe, hidden, affine, src_rgb, dst_rgb):
    """Refine a global pose using locally weighted linearized optical flow.

    The lattice is independent of the positions and sizes of the edit masks.
    A local correction is accepted only when it improves a disjoint probe set.
    No displacement is learned at a hidden point; visible estimates extend
    into holes through the fixed spatial support.
    """
    h,w=unsafe.shape
    grid=max(4, round(min(h,w)/32))
    pitch=max(2, grid//2)
    y,x=np.mgrid[pitch//2:h:pitch,pitch//2:w:pitch]
    keep=~hidden[y,x]
    y,x=y[keep],x[keep]
    sy,sx=_map(affine,y,x)
    idx = _valid(unsafe,sy,sx)
    if idx.size < 120:
        return None
    y,x,sy,sx = y[idx],x[idx],sy[idx],sx[idx]
    photo = np.abs(_sample(src_rgb,sy,sx)-dst_rgb[y,x]).mean(axis=-1)
    if (photo>16.).mean()<.02:
        return None
    original = np.abs(_sample(source[-1],sy,sx)[:,0]-target[-1][y,x,0])
    if (original>12).mean() < .018:
        return None
    shape=((h+grid-1)//grid, (w+grid-1)//grid)
    cells=y//grid,x//grid
    bins=cells[0]*shape[1]+cells[1]
    check=(y//pitch+x//pitch)%2==0
    def pool(ids,value,width):
        counts=np.bincount(bins[ids],weights=value,minlength=shape[0]*shape[1])
        return uniform_filter(counts.reshape(shape),size=width,mode='constant')*(width*width)
    dy,dx=np.zeros(shape),np.zeros(shape)
    for (src,dst),support,loops in zip(zip(source,target), (11,7),(5,4)):
        for _ in range(loops):
            ry,rx=sy+dy[cells],sx+dx[cells]
            ids=_valid(unsafe,ry,rx)
            ids=ids[~check[ids]]
            if ids.size<40:
                return None
            v,gy,gx=_sample(src,ry[ids],rx[ids]).T
            residual=dst[y[ids],x[ids],0]-v
            weight=1/(1+(residual/14.)**2)
            # Linearize about each probe's current displacement, then pool
            # the normal equations on a regular grid. Empty cells use zero.
            rhs=residual+gy*dy[cells][ids]+gx*dx[cells][ids]
            xx,yy,xy,xb,yb = (pool(ids,weight*term,support) for term in
                                (gx*gx,gy*gy,gx*gy,gx*rhs,gy*rhs))
            xx+=8
            yy+=8
            det=np.maximum(xx*yy-xy*xy,1e-5)
            dy_new=(xx*yb-xy*xb)/det
            dx_new=(yy*xb-xy*yb)/det
            dy+=np.clip(dy_new-dy,-2,2)
            dx+=np.clip(dx_new-dx,-2,2)
    ry,rx=sy+dy[cells],sx+dx[cells]
    ids = _valid(unsafe,ry,rx)
    ids = ids[check[ids]]
    if ids.size < 40:
        return None
    err=np.abs(_sample(source[-1],ry[ids],rx[ids])[:,0]-target[-1][y[ids],x[ids],0])
    old=pool(ids,np.minimum(original[ids],28),7)
    new=pool(ids,np.minimum(err,28),7)
    n=pool(ids,np.ones(len(ids)),7)
    # No average improvement, no change to the original camera pose.
    better=(n>=8)&(old-new > np.maximum(.4*n,.1*old))
    if not np.any(better):
        return None
    return grid, np.stack([dy*better,dx*better])


def _apply(flow,y,x):
    if flow is None:
        return (0.,0.)
    cell, field=flow
    loc=np.stack([y/cell-.5,x/cell-.5])
    return map_coordinates(field[0],loc,order=1,mode='nearest'), map_coordinates(field[1],loc,order=1,mode='nearest')


def _fit_motion(visible, masks, forward, backward, rgb):
    count=len(masks)
    anchor=count//2
    occ=[_expand(m,5) for m in masks]
    dest=[None]*count
    src=[None]*count
    ref=_make_features(visible[anchor])
    for t,f in enumerate(forward):
        if f is None or t==anchor:
            continue
        current=_make_features(visible[t])
        dest[t]=_fit_tile(ref,current,occ[anchor],occ[t],f,rgb[anchor],rgb[t])
        src[t]=_fit_tile(current,ref,occ[t],occ[anchor],backward[t],rgb[t],rgb[anchor])
    return dest,src


def _project(y,x,t,s,poses,flow):
    start,end=poses
    forward,backward=flow
    cy,cx=_map(start[t],y,x)
    dy,dx=_apply(forward[t],y,x)
    cy,cx=cy+dy,cx+dx
    py,px=_map(end[s],cy,cx)
    dy,dx=_apply(backward[s],cy,cx)
    return py+dy,px+dx


def _project_cycle(y,x,t,s,poses,flow):
    """Independently fit reverse motion, check, then symmetrize."""
    start,end=poses
    fy,fx=_project(y,x,t,s,poses,flow)
    by,bx=_project(fy,fx,s,t,poses,flow)
    ey,ex=by-y,bx-x
    inv=np.linalg.inv((end[t] @ start[s])[:2,:2])
    sy=fy-.5*(inv[0,0]*ey+inv[0,1]*ex)
    sx=fx-.5*(inv[1,0]*ey+inv[1,1]*ex)
    return sy,sx,np.hypot(ey,ex)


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
    sy,sx,_ = pose(y,x)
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
    # Stabilize gains supported only by codec jitter or a few outliers.
    delta = np.minimum(32,raw)-np.minimum(32,residual)
    denom = np.maximum(count,1.)
    improvement = pool(check*delta)/denom
    spread = np.maximum(pool(check*delta**2)/denom-improvement**2,0.)
    strength = np.clip((improvement-2*np.sqrt(spread/denom)-1.)/3.,0.,1.)
    weight = strength[y[valid]//cell,x[valid]//cell]
    d = raw*(1.-weight)+residual*weight
    mu = pool(check*np.minimum(32,d))/denom
    tail = pool(check*(d > 20))/denom
    confidence = 1./(1.+(mu/8.)**4 + (tail/.125)**2)
    # For large holes, flat probes may be scarce. Back off to the visible
    # image prior only when *both* its mean and upper tail support stability.
    prior = 1./(1.+(np.minimum(raw,32).mean()/5.)**4+((raw>16).mean()/.024)**2)
    idx=edit_y//cell,edit_x//cell
    q = np.where((n>=6)&(count>=6),confidence,prior**2)[idx]
    adjust = 1.+strength[idx]*(field(edit_y,edit_x)-1.)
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
    poses=to_ref,from_ref
    motion=_fit_motion(visible,masks,to_ref,from_ref,frames)
    del visible
    # Matched optical supports: do not classify subpixel interpolation
    # error as motion. Radius two fits wholly outside the expanded masks.
    probe = [gaussian_filter(b.astype(np.float32),(.85,.85,0),truncate=2.5) for b in baseline]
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
            def pose(y0,x0):
                return _project_cycle(y0,x0,t,s,poses,motion)
            sy,sx,cycle=pose(y,x)
            ids = _valid(reject[s],sy,sx)
            if not len(ids):
                continue
            support_pair = _witness(context,probe[s],reject[s],pose)
            if support_pair is None:
                continue
            q,adjust = support_pair
            cyc=cycle[ids]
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
