"""Two-plane visible donor recovery for a short offline RGB shot.

All motion is estimated from visible structural detail. No camera path,
reference, scenario labels, scorer or filename is available to inference.
Any unsupported pixels retain the original erasure. CPU, NumPy/SciPy.
"""
from __future__ import annotations

import numpy as np
from scipy import fft, ndimage as ndi


def _features(rgb, visible):
    """Local contrast with normalized convolution, ignoring hidden RGB."""
    y = rgb.astype(np.float32).mean(-1)
    around = ndi.gaussian_filter(visible.astype(np.float32), (0,1.8,1.8))
    avg = ndi.gaussian_filter(y*visible, (0,1.8,1.8)) / np.maximum(around,1e-6)
    detail = np.where(visible, (y-avg)/(avg+16), 0)
    return np.tanh(6*detail)


def _sync(features, suppress=None, trace=None):
    """Discrete displacement synchronization; require multi-view agreement.

    Infer integer displacement between image pairs. A vote from a third
    view counts only if the two edges predict the same displacement. A
    single aperiodic surface gives many consistent cycles; a weak or
    repetitive correlation does not. Do not force a trajectory when the
    evidence graph is too small.
    """
    n,h,w = features.shape
    spectra = fft.rfft2(features, axes=(-2,-1))
    disp = np.zeros((n,n,2),np.int32)
    score = np.zeros((n,n),np.float32)
    yy = np.arange(h)
    xx = np.arange(w)
    yy = np.where(yy>h//2,yy-h,yy)
    xx = np.where(xx>w//2,xx-w,xx)
    possible = (np.abs(yy[:,None]) < h*.4) & (np.abs(xx[None,:]) < w*.4)
    for i in range(n-1):
        idx = np.arange(i+1,n)
        cross = spectra[i].conj()[None]*spectra[idx]
        cc = fft.irfft2(cross / np.maximum(np.abs(cross), 1e-6)**.82,
                        s=(h,w),axes=(-2,-1))
        sd = np.sqrt(np.mean(cc**2,axis=(1,2)))
        cc[:,~possible] = 0
        if suppress is not None:
            y,x = (suppress[idx]-suppress[i]).T
            cc[np.arange(len(idx)),y % h,x % w] = 0
        r = np.arange(len(idx))
        best = cc.reshape(len(idx),-1).argmax(axis=1)
        a,b = np.divmod(best,w)
        z = cc[r,a,b]/np.maximum(sd,1e-6)
        disp[i,idx,0],disp[i,idx,1]=yy[a],xx[b]
        disp[idx,i]=-disp[i,idx]
        score[i,idx]=score[idx,i]=np.clip((z-6)/16,0,1)
    # Consider each possible anchor in turn. Consistency is measured on
    # the remaining pair graph without a camera-speed prior.
    closes = np.all((disp[:,None,:,:]-disp[:,:,None,:])==disp[None],axis=-1)
    agreement = closes * score[None]
    support = agreement.sum((1,2))
    anchor = int(np.argmax(support))
    if support[anchor] < max(3,.12*n*(n-1)):
        return None
    p = disp[anchor].copy()
    for _ in range(2):
        # Weighted displacement mode against all other views.
        votes = p[None,:,:] - disp
        agrees = np.all(votes[:,:,None,:] == votes[:,None,:,:],axis=-1)
        confidence = np.sum(agrees * score[:,None,:],axis=-1)
        best = np.arange(n),confidence.argmax(axis=1)
        p = votes[best]
    good = confidence[best] > max(1.35,.21*(n-1))
    if good.sum()<max(3,.5*n):
        return None
    p -= np.rint(np.median(p[good],axis=0)).astype(np.int32)
    if trace is not None:
        trace.append(dict(shift=p.tolist(), trusted=good.tolist(),
                     score=np.round(confidence[best],2).tolist()))
    return p,good


def _layout(p, shape):
    """Map frame coordinates to a canvas where one layer is still."""
    h,w=shape
    top=p.max(axis=0)-p
    extent=(top.max(axis=0)+[h,w]).tolist()
    return tuple(extent),[(slice(y,y+h),slice(x,x+w)) for y,x in top]


def _pack(local,layout):
    shape,crops=layout
    out=np.zeros((len(local),*shape,*local.shape[3:]),local.dtype)
    for dst,src,box in zip(out,local,crops):
        dst[box]=src
    return out


def _unpack(stack,layout):
    return np.stack([a[box] for a,box in zip(stack,layout[1])])


def _median(z, v, frac=.5):
    # No NaNs for never-observed sites. Input scalar fields only.
    k = np.rint((np.maximum(v.sum(0),1)-1)*frac).astype(int)
    z = np.sort(np.where(v,z,np.inf),axis=0)
    out=np.take_along_axis(z,k[None], axis=0)[0]
    return np.where(np.isfinite(out),out,0)


def _motion(rgb,bad,log=None):
    n,h,w=bad.shape
    v = ~bad
    feat=_features(rgb,v)
    border_y = np.minimum(np.arange(h),np.arange(h)[::-1])[:,None] / h
    border_x = np.minimum(np.arange(w),np.arange(w)[::-1])[None,:] / w
    border = np.exp(-6*np.minimum(border_y,border_x)).astype(np.float32)
    trace=[] if log is not None else None
    main=_sync(feat*(.25+border),trace=trace)
    if main is None:
        return None,None
    p,good=main
    layout=_layout(p,(h,w))
    a=_pack(feat,layout)
    ok=_pack(v & good[:,None,None],layout)
    center=_median(a,ok)
    residual=_unpack(np.abs(a-center)*ok,layout)
    # Use structural discrepancy on the stabilized visible background
    # to suppress the primary surface in the second correlation pass.
    mix=np.clip((ndi.uniform_filter(residual,(1,7,7))-.018)*9,0,1)
    aux = _sync(feat * mix, suppress=p,trace=trace)
    if log is not None:
        log.update(trace=trace, residual=float(residual.mean()),dyn=float(mix.mean()))
    if aux is not None:
        q,active=aux
        common=active & good
        diff=(q-p)[common]
        if len(diff)<3 or np.ptp(diff,axis=0).max()<2:
            aux=None
    return main,aux

def _cost_plane(raw, valid, layout, feat):
    """Transfer residuals in illumination-invariant local features."""
    ok = _pack(valid,layout)
    y = raw.astype(np.float32).mean(-1)+12
    total = np.zeros_like(ok, dtype=np.float32)
    for a,weight in ((feat,1.),((raw[...,0]-y+12)/y,.5),((raw[...,2]-y+12)/y,.5)):
        data = _pack(a,layout)
        center = _median(data,ok)
        total += weight*np.minimum(np.abs(data-center),.4)
    return _unpack(total,layout)*valid


def _residuals(rgb,valid,layout):
    """RGB error under each motion after a first illumination fit."""
    packed=_pack(rgb,layout)
    seen=_pack(valid,layout)
    corrected=packed
    center=np.stack([_median(channel,seen) for channel in corrected.transpose((3,0,1,2))],axis=-1)
    discrepancy=np.abs(corrected-center[None]).mean(-1)
    return _unpack(np.minimum(discrepancy,32),layout)*valid


def _clean_support(seed, shape):
    label,k=ndi.label(seed)
    keep=np.bincount(label.ravel())>=max(48,np.prod(shape)//190)
    keep[0]=False
    return ndi.binary_fill_holes(keep[label])


def _separate(raw,bad,main,aux,log=None):
    """Identify a coherent second surface; no fixed support geometry.

    Compare visible reconstruction error in each coordinate system.
    Establish a seed first from local contrast and chromaticity. Estimate
    a smooth illumination model per surface from the seed, then relabel
    using full-RGB residuals. At plate boundaries color consistency is
    sharper than patch responses that straddle both surfaces.
    """
    if aux is None:
        return None
    p,cam=main
    q,surface=aux
    shape=bad.shape[1:]
    valid=(~bad)&(cam&surface)[:,None,None]
    feat=_features(raw,~bad)
    l0=_layout(p,shape)
    l1=_layout(q,shape)
    n=_pack(valid,l1).sum(0)
    covered=n>=3
    def score(err0,err1,floor):
        count=np.maximum(n,1)
        a=_pack(err0,l1).sum(0)/count
        b=_pack(err1,l1).sum(0)/count
        return (a-b-floor*.3)/(a+b+floor)
    contrast=score(_cost_plane(raw,valid,l0,feat),_cost_plane(raw,valid,l1,feat),.025)
    rough=_clean_support(covered&(ndi.uniform_filter(contrast,7)>.10),shape)
    if rough.sum()<.02*np.prod(shape):
        return None
    starts=np.stack([rough[box] for box in l1[1]])
    field=_shared_light(raw,bad,((main,~starts),(aux,starts)))
    corrected=raw/field[...,None]
    color=score(_residuals(corrected,valid,l0),_residuals(corrected,valid,l1),4)
    evidence=(.75*color+.25*contrast)*covered
    context=ndi.uniform_filter(evidence,5)
    mask=_clean_support(covered&((.65*evidence+.35*context)>.08),shape)
    plane=ndi.median_filter(mask,size=3)
    if plane.sum()<.02*np.prod(shape):
        return None
    if log is not None:
        log.update(plane_size=int(plane.sum()),median_vote=float(np.median(evidence[plane])),
                   shape=list(plane.shape))
    return np.stack([plane[box] for box in l1[1]]) & surface[:,None,None]


def _basis(y,x):
    # Chebyshev polynomials are bounded on the support square.
    yy=[np.ones_like(y),y]
    xx=[np.ones_like(x),x]
    for _ in range(2,6):
        yy.append(2*y*yy[-1]-yy[-2])
        xx.append(2*x*xx[-1]-xx[-2])
    basis=[]
    for i in range(6):
        for j in range(i+1):
            basis.append(yy[j]*xx[i-j])
    return np.stack(basis,axis=-1)


def _moving_shadow(centers,layout,lum,seen):
    """A cast shadow can be repeated in object coordinates, not scene ones.

    Start from an upper exposure-corrected quantile. Predict a dark patch
    from *other* observations at the same offset from the removal mask,
    then veto the dark sample rather than trying to guess its true color.
    A moving intensity change alone is insufficient for this veto.
    """
    local=_unpack(seen,layout)
    h,w=local.shape[1:]
    target=_layout(centers,(h,w))
    high=_median(lum,seen,.84)
    deficit=(high-lum)/(high+10)
    dark=_unpack(seen&(deficit>.09),layout)
    count=_pack(local,target).sum(0)
    votes=_pack(dark,target).sum(0)
    stable=(votes>=3)&(votes>.5*count)
    stable=ndi.uniform_filter(stable.astype(np.float32),3)>.45
    footprint=np.stack([stable[box] for box in target[1]])
    return _pack(footprint&dark,layout)


def _predictable(colors,visible,target):
    """Independent time-block check for instability invisible after trimming.

    A robust mean can fit a minority of observations very precisely. Check
    instead if samples predict a held-out block, without using the robust
    weights that selected them. Reject areas where repeated tiling would
    erase genuine motion. Only a transfer test, not a calibrated bound.
    """
    n=len(colors)
    fold=(np.arange(n)//max(1,n//6))%2
    known=np.zeros_like(visible)
    conflicts=np.zeros_like(visible)
    for k in range(2):
        test=fold==k
        train=~test
        center=np.stack([_median(c[train],visible[train])
                         for c in colors.transpose((3,0,1,2))],axis=-1)
        v=visible[test]&(visible[train].sum(0)>=2)
        d=np.abs(colors[test]-center).mean(-1)
        known[test]=v
        conflicts[test]=v&(d>12)
    count=known.sum(0)
    error=conflicts.sum(0)
    # A few self-consistent pixels in an otherwise unpredictable
    # region cannot certify that the whole surface is still. Abstain
    # on this surface when a quarter of available tests fail.
    tested=int(count[target].sum())
    if tested<32 or error[target].sum()*4>=tested:
        return np.zeros_like(target),False,known,conflicts
    total=ndi.uniform_filter(count.astype(np.float32),9)
    failure=ndi.uniform_filter(error.astype(np.float32),9)
    return ((total<.25)|(failure<.25*total))&((count<3)|(error<=.4*count)),True,known,conflicts


def _centers(mask):
    # Translation tracks of the foreground are used only to veto cast
    # shadows. Unseen or fragmented targets do not become donor sources.
    p=np.zeros((len(mask),2),dtype=np.int32)
    has=mask.any(axis=(1,2))
    for j in np.where(has)[0]:
        y,x=np.where(mask[j])
        p[j]=np.rint([y.mean(),x.mean()])
    p[~has]=np.rint(np.median(p[has],axis=0)).astype(np.int32)
    return p


def _complete(template, reliable, no_donors, domain, target, singles, limit):
    """Interpolate small gaps in *one* surface, not in the composite image.

    A camera-only fallback can paint the wrong moving surface into a hole.
    For unsupported texels solve a four-neighbor Dirichlet problem on the
    reconstructed layer, with reflection where the layer itself ends. Reject
    deep or weakly bounded holes. A lone unverified observation is a soft
    anchor, never counted as a confirmed multi-view observation.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    valid = domain & reliable
    missing = domain & no_donors & ~reliable
    gaps=np.zeros_like(missing)
    if not (missing & target).any() or not valid.any():
        return template,gaps
    label,count=ndi.label(missing)
    near=ndi.distance_transform_edt(~valid)<=limit
    # Only components completely covered by the distance threshold and
    # with enough known neighbors can be extended.
    size=np.bincount(label.ravel(),minlength=count+1)
    unknown=np.bincount(label[~near],minlength=count+1)
    focus=np.bincount(label[target],minlength=count+1)
    boundary=missing & ndi.binary_dilation(valid)
    edges=np.bincount(label[boundary],minlength=count+1)
    keep=(size<=4096)&(unknown==0)&(focus>0)&(edges>=np.sqrt(size))
    keep[0]=False
    gaps=keep[label]
    if not gaps.any():
        return template,gaps
    y,x=np.where(gaps)
    ids=np.full(gaps.shape,-1,np.int32)
    ids[y,x]=np.arange(len(y))
    prior=1.5*singles[y,x].astype(float)
    rhs=template[y,x]*prior[:,None]
    degree=prior.copy()
    rows,cols=[],[]
    for dy,dx in ((0,-1),(0,1),(-1,0),(1,0)):
        sy,sx=y+dy,x+dx
        v=np.where((sy>=0)&(sy<len(ids))&(sx>=0)&(sx<ids.shape[1]))[0]
        sy,sx=sy[v],sx[v]
        at=ids[sy,sx]
        fixed=valid[sy,sx]
        degree[v]+=(at>=0)|fixed
        rhs[v[fixed]]+=template[sy[fixed],sx[fixed]]
        rows.append(v[at>=0])
        cols.append(at[at>=0])
    row,col=np.concatenate(rows),np.concatenate(cols)
    adjacency=sparse.coo_matrix((np.ones(len(row)),(row,col)),shape=(len(y),len(y)))
    solution=spsolve((sparse.diags(degree)-adjacency).tocsc(),rhs)
    if not np.isfinite(solution).all():
        return template,np.zeros_like(gaps)
    filled=template.copy()
    filled[y,x]=solution
    return filled,gaps


def _shared_light(raw,bad,layers):
    """A common smooth exposure model for two moving surfaces.

    In log intensities each observed scene point has one unknown
    reflectance and a frame-specific illumination term in *image*
    coordinates. Eliminate the per-point terms by a weighted Schur
    complement. The remaining normal equations have T x K rows, K the
    number of 2D polynomial terms. A small ridge penalty fixes the gauge.
    The fit sees only unmasked points, and localized effects are robust
    outliers rather than a global exposure change.
    """
    n,h,w=bad.shape
    groups=[]
    for (shift,good),support in layers:
        layout=_layout(shift,(h,w))
        visible=(~bad)&support&good[:,None,None]
        seen=_pack(visible,layout)
        y,x=np.where(seen.sum(0)>=3)
        if len(y)<120:
            continue
        take=np.linspace(0,len(y)-1,min(len(y),1200),dtype=int)
        y,x=y[take],x[take]
        top=shift.max(0)-shift
        uy=(y[None]-top[:,0,None]).clip(0,h-1)
        ux=(x[None]-top[:,1,None]).clip(0,w-1)
        ids=np.arange(n)[:,None],uy,ux
        z=raw[ids].mean(-1)
        ok=seen[:,y,x]&(z>=10)
        groups.append((np.log(np.maximum(z,1.)),ok,uy,ux))
    if not groups:
        return np.ones((n,h,w),np.float32)
    z,ok,uy,ux = (np.concatenate(pieces,axis=1) for pieces in zip(*groups))
    center=_median(z,ok)
    if (ok & (np.abs(z-center)>.025)).sum() < .005*ok.sum():
        return np.ones((n,h,w),np.float32)
    a=_basis(2*uy/(h-1)-1.,2*ux/(w-1)-1.)
    k=a.shape[-1]
    beta=np.zeros((n,k))
    reg=np.diag(np.tile(np.repeat(np.arange(1.,7.)**4,np.arange(1,7)),n)*.003)
    for scale in (.25,.15,.08,.045,.025,.018):
        err=z-np.einsum('ijk,ik->ij',a,beta)-center
        weight=ok/(1+(err/scale)**2)**1.5
        denom=np.maximum(weight.sum(axis=0),1.e-8)
        at=(a*weight[...,None]).transpose(0,2,1)
        gram=at@a
        # Remove the latent per-pixel reflectance by weighted centering
        # of the design matrix. Sample points remain paired across frames.
        mean=at.reshape(n*k,-1)/np.sqrt(denom)
        lhs=reg-mean@mean.T
        for i,block in enumerate(gram):
            s=slice(i*k,(i+1)*k)
            lhs[s,s]+=block
        diff=z-(weight*z).sum(0)/denom
        rhs=np.einsum('ikj,ij->ik',at,diff).ravel()
        beta=np.linalg.solve(lhs,rhs).reshape(n,k)
        center=(weight*(z-np.einsum('ijk,ik->ij',a,beta))).sum(0)/denom
    y,x=np.indices((h,w),dtype=np.float32)
    design=_basis(2*y/(h-1)-1.,2*x/(w-1)-1.).reshape(-1,k)
    field=beta.astype(np.float32)@design.T
    return np.exp(field.reshape(n,h,w).clip(-1.,1.))


def _matte(raw,bad,main,aux,moving,shared):
    """Resolve ambiguous layer boundaries after global-light calibration.

    Initial segmentation assumes a static scene point can be seen through
    the translating layer. Relearn the camera template using only views
    assigned to the static layer. Each visible point in the candidate
    second layer then compares the two colors where both have support.
    """
    p,cam=main
    q,plane=aux
    h,w=bad.shape[1:]
    layout0=_layout(p,(h,w))
    layout1=_layout(q,(h,w))
    ok=(~bad)&(cam&plane)[:,None,None]
    values=raw.astype(np.float32)/shared[...,None]

    def estimate(layout,visible):
        data=_pack(values,layout)
        v=_pack(visible,layout)
        ref=np.stack([_median(c,v,.6) for c in data.transpose((3,0,1,2))],axis=-1)
        residual=np.abs(data-ref).mean(-1)
        reliable=((residual<10)&v).sum(0)>=2
        r=np.minimum(residual,24)
        return _unpack(r,layout),np.stack([reliable[box] for box in layout[1]])

    e0,v0=estimate(layout0,ok&~moving)
    e1,v1=estimate(layout1,ok)
    belief=_pack(moving,layout1).any(0)
    both=_pack(ok&v0&v1,layout1)
    n=both.sum(0)
    score=_pack((e0-e1)/(e0+e1+5),layout1)
    delta=(score*both).sum(0)/np.maximum(n,1)
    contour=ndi.maximum_filter(belief,11)
    change=contour&(n>=3)&(np.abs(delta)>.2)
    matte=np.where(change,delta>0,belief)
    regular=ndi.median_filter(matte,3)
    matte=np.where(np.abs(delta)>.5,matte,regular)
    return np.stack([matte[box] for box in layout1[1]])&plane[:,None,None]


def _paint_layer(raw,bad,motion,support,centers,mask,robust=True,check=True,complete=False,shared=None):
    shift,good=motion
    layout=_layout(shift,bad.shape[1:])
    seen=_pack((~bad)&support&good[:,None,None],layout)
    rgb=_pack(raw,layout)
    n=seen.sum(axis=0)
    if shared is not None:
        shade=_pack(shared,layout)
        gain=np.where(shade>0,shade,1.)
    else:
        gain=np.ones_like(seen,np.float32)
    colors=rgb.astype(np.float32)/gain[...,None]
    lum=colors.mean(-1)
    if check:
        shadow=_moving_shadow(centers,layout,lum,seen)
        seen=seen&~shadow
        n=seen.sum(0)
    mid=_median(lum,seen)
    if robust:
        high=_median(lum,seen,.8)
        # Select the bright mode only if there is a large drop within the
        # consensus. Once exposure is removed, a dark tail suggests a shadow.
        center=np.where(high-mid>np.maximum(9,high*.09),high,mid)
        weights=seen/(1+((lum-center)/(4+.02*center))**2)**2
    else:
        weights=seen.astype(np.float32)
    total=weights.sum(axis=0)
    template=(weights[...,None]*colors).sum(0)/np.maximum(total[...,None],1e-6)
    # In an unchanged integer-aligned surface an exact RGB majority
    # is a better witness than a floating-point weighted average.
    if robust and np.all(gain==1):
        center=np.stack([_median(c,seen) for c in colors.transpose((3,0,1,2))],axis=-1)
        exact=(seen & (colors==center).all(axis=-1)).sum(0)
        fixed=(exact>=2)&(2*exact>n)
        template[fixed]=center[fixed]
    dev=np.abs(colors-template).mean(-1)
    spread=(dev*weights).sum(0)/np.maximum(total,1e-6)
    # Retain fallback at locations with insufficient or disagreeing donors.
    reliable=(n>=2)&(total>=1.35)&(spread<8)&(total>n*.16)
    target=_pack(mask&support&good[:,None,None],layout).any(0)
    known=np.zeros_like(mask)
    conflicts=np.zeros_like(mask)
    if check:
        predictable,active,anchors,failures=_predictable(colors,seen,target)
        reliable &= predictable
        known,conflicts=_unpack(anchors,layout),_unpack(failures,layout)
        if not active:
            return raw,np.zeros_like(mask),np.zeros_like(mask),known,conflicts
    gaps=np.zeros_like(reliable)
    if complete:
        domain=_pack(support&good[:,None,None],layout).any(0)
        limit=max(4.,.1*min(bad.shape[1:]))
        template,gaps=_complete(template,reliable,n<2,domain,target,n==1,limit)
    out=_unpack(template[None]*gain[...,None],layout)
    visible=np.stack([reliable[box] for box in layout[1]])
    filled=np.stack([gaps[box] for box in layout[1]])
    route=support&good[:,None,None]
    return out,visible&route,filled&route,known,conflicts


def _predict(raw, supplied, fallback, *, layers=True, light=True, robust=True, check=True, complete=True, matte=True, local=True, log=None):
    mask=supplied!=0
    n,h,w=mask.shape
    out=fallback.copy()
    used=np.zeros_like(mask)
    if n<3 or min(h,w)<16 or not mask.any():
        return out,used
    bad=ndi.maximum_filter(mask,(1,5,5))
    # Remove hidden RGB before any registration or transfer.
    raw=np.where(bad[...,None],np.uint8(0),raw)
    main,aux=_motion(raw,bad,log)
    if main is None:
        return out,used
    moving=_separate(raw,bad,main,aux,log) if layers else None
    if moving is None:
        moving=np.zeros_like(mask)
    centers=_centers(mask)
    provenance=np.zeros(mask.shape,np.uint8)
    checked=np.zeros_like(mask)
    conflict=np.zeros_like(mask)
    tracks=((main,~moving),(aux,moving))
    sources=tracks if moving.any() else tracks[:1]
    shared=_shared_light(raw,bad,sources)
    if moving.any() and matte:
        moving=_matte(raw,bad,main,aux,moving,shared)
        tracks=((main,~moving),(aux,moving))
        if log is not None:
            log.update(plane_after=int(moving.sum((1,2)).max()))
    for index,(motion,support) in enumerate(tracks,1):
        if not np.any(mask&support):
            continue
        color,ok,filled,known,failures=_paint_layer(raw,bad,motion,support,centers,mask,robust,check,
                                     complete and moving.any(),shared if light else None)
        route=mask&(ok|filled)
        provenance[mask&ok]=index
        provenance[mask&filled]=index+2
        checked|=known
        conflict|=failures
        out[route]=np.rint(color[route]).clip(0,255).astype(np.uint8)
        used |= route
    if local and check:
        # A third moving object can cross both reconstructed surfaces at
        # a particular time. Check local disagreement at that time too.
        radius=max(9,min(h,w)//7)
        window=(1,radius*2+1,radius*2+1)
        def neighbors(v):
            return ndi.uniform_filter(v.astype(np.float32),window,mode='constant')
        count=neighbors(checked)
        rejected=used&(count>.02)&(neighbors(conflict)>.25*count)
        out[rejected]=fallback[rejected]
        used[rejected]=False
        provenance[rejected]=0
    if log is not None:
        log.update(interpolated=int((provenance>2).sum()),
                   direct=int(((provenance>0)&(provenance<=2)).sum()),
                   vetoed=int(rejected.sum()) if local and check else 0)
    return out,used


def recover(raw, supplied, fallback):
    """Restore only supplied mask pixels; unsupported ones keep fallback."""
    if (raw.ndim!=4 or raw.shape[-1]!=3 or fallback.shape!=raw.shape or
            raw.dtype!=np.uint8 or fallback.dtype!=np.uint8):
        raise ValueError("expected matching uint8 T,H,W,3 videos")
    if supplied.shape!=raw.shape[:3]:
        raise ValueError("expected supplied T,H,W mask")
    return _predict(raw,supplied,fallback)

