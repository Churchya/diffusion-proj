"""Independent, post-prediction diagnostics, fixed to development M_0017 f72.
Never run method selection or touch the sealed controls. The pairwise warp
below is a local affine surrogate, not external optical flow or official WE.
"""
import numpy as np
from guarded_residual import (_track, _clean, _interior, _sample, _grid,
    _support, _robust_center, _features, _fit, _matrix, _expand)
from isolate_spike import repair

def raw_scores(frames, safe, t, s, mats, fixed):
    # Exclude all locations targeted by the cross-check itself.
    xy=np.stack(np.where(safe[t]))
    keep=np.ones(xy.shape[1],bool)
    keep[::max(1,xy.shape[1]//10000)]=False
    xy=xy[:,keep]
    target=frames[t,xy[0],xy[1]]
    joint=np.ones(xy.shape[1],bool)
    values={}
    for name,m in [('G',mats),('GX',fixed)]:
        M=m[s]@np.linalg.inv(m[t])
        sy,sx=M[:2,:2] @ xy + M[:2,2,None]
        idx=_interior(sy,sx,*safe.shape[1:])
        idx=idx[_clean(sy[idx],sx[idx],~safe[s])]
        ok=np.zeros_like(joint)
        ok[idx]=True
        joint &= ok
        e=np.zeros(len(ok),np.float32)
        e[idx]=np.abs(_sample(frames[s],sy[idx],sx[idx])-target[idx]).mean(axis=-1)
        values[name]=e
    return dict(n=int(joint.sum()),**{k:float(e[joint].mean()) for k,e in values.items()})

def direct(raw,mask,base,unsafe,mats,t,p):
    # This duplicates the observed route in the pinned G source to separate
    # positive direct-donor weight from changes due only to model outputs.
    y,x=np.where(mask[t])
    n=len(raw)
    grid=_grid(~unsafe[t],y,x)
    choices=sorted(set(np.linspace(0,n-1,min(n,17),dtype=int))|{t-4,t-2,t-1,t+1,t+2,t+4})
    samples=[]; weights=[]; donor_frames={}
    for s in choices:
        if s==t or not 0<=s<n or mats[s] is None:continue
        M=mats[s] @ np.linalg.inv(mats[t])
        score=_support(raw[t],raw[s],unsafe[s],M,grid)
        sy,sx=M[:2,:2] @ np.stack((y,x)) + M[:2,2,None]
        idx=_interior(sy,sx,*mask.shape[1:])
        if not len(idx):continue
        idx=idx[_clean(sy[idx],sx[idx],unsafe[s])]
        v=np.zeros(len(y),np.float32);v[idx]=score[idx]
        a=np.zeros((len(y),3),np.float32);a[idx]=_sample(raw[s],sy[idx],sx[idx])
        donor_frames[int(s)]=int((v>.2).sum())
        samples.append(a);weights.append(v)
    vis=np.stack(weights)
    _,spread,avail=_robust_center(np.stack(samples),vis)
    count=(vis>.2).sum(axis=0)
    two=(count>=2)&(vis.sum(axis=0)>=1)
    moved=np.abs(raw[t,y,x].astype(np.int16)-base[t,y,x]).mean(axis=1,dtype=np.float32)>8
    # All remaining factors in v are strictly positive under these tests.
    active=two & moved & (avail>0) & (spread<20)
    edit=np.any(p[t,y,x]!=base[t,y,x],axis=1)
    return dict(mask=len(y),zero=int((count==0).sum()),one=int((count==1).sum()),
                visible=int(two.sum()),positive_direct_weight=int(active.sum()),
                edited=int(edit.sum()),edited_with_direct_weight=int((edit&active).sum()),
                edited_without_direct=int((edit & ~active).sum()),
                strong_frame_counts=donor_frames)

def pair(raw,mask,unsafe,t,s):
    # New, direct fit between adjacent raw frames. Never use the submitted
    # trajectory nor the reference. Start at zero, not at G/GX's prediction.
    clean=np.where(mask[...,None],np.uint8(0),raw)
    af,bf=[_features(clean[k],_expand(unsafe[k],4)) for k in (t,s)]
    model=_fit(af,bf,unsafe[s],np.zeros(2))
    assert model is not None
    M=_matrix(model,mask.shape[1:])
    y,x=np.where(mask[t])
    sy,sx=M[:2,:2] @ np.stack((y,x)) + M[:2,2,None]
    idx=_interior(sy,sx,*mask.shape[1:])
    # Score only where the four interpolation taps are also in the mask.
    idx=idx[_clean(sy[idx],sx[idx],~mask[s])]
    assert len(idx)>0
    return (t,s,y[idx],x[idx],sy[idx],sx[idx],M.tolist())

def warps(q,methods,ref):
    t,s,y,x,sy,sx,M=q
    def error(clip):
        return clip[t,y,x].astype(np.float32)-_sample(clip[s],sy,sx)
    er=error(ref)
    scores=dict(target=t,source=s,n=len(y),matrix=M,clean_reference_warp=float(np.abs(er).mean()))
    for k,clip in methods.items():
        e=error(clip)
        scores[k]={'rgb_warp':float(np.abs(e).mean()),'residual_warp':float(np.abs(e-er).mean())}
    return scores

def audit(raw,mask,b,g,p,load_ref):
    t=72
    mats,reject=_track(raw,mask,b)
    delta=np.abs(raw.astype(np.int16)-b).mean(axis=-1,dtype=np.float32)
    unsafe=reject | (delta>12)
    trace=[]
    fixed=repair(raw,unsafe,mats,trace)
    assert [v['t'] for v in trace if v['accept']]==[72]
    summary=dict(crosscheck=trace, score_f72={},direct={},visible={},affine={})
    for name,m,clip in [('G',mats,g),('GX',fixed,p)]:
        summary['direct'][name]=direct(raw,mask,b,unsafe,m,t,clip)
    local={}
    for s in (71,73):
        summary['visible'][s]=raw_scores(raw,~unsafe,t,s,mats,fixed)
        local[s]=pair(raw,mask,unsafe,t,s)
    # This is the first reference access in this audit.
    ref=load_ref()
    methods={'B':b,'G':g,'GX':p}
    for s in local:
        summary['affine'][s]=warps(local[s],methods,ref)
    for m,arr in methods.items():
        summary['score_f72'][m]=float(np.abs(arr[t][mask[t]].astype(np.int16)-ref[t][mask[t]]).mean())
    return summary
