"""Independent Study B fixture. No diffusion, hidden-pixel donors, or archive inputs."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import binary_erosion,binary_dilation,distance_transform_edt,gaussian_filter

T,H,W=17,160,240
MODES=("exact","eroded","dilated")
SPLITS={"validation":range(8),"confirmation":range(8,40)}

def checksum(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def inventory(corne, previous):
    # Name-based split only: no loading pixels here.
    names={p.name for p in (corne/"shot").glob("*.png")} - {"000111.png"}
    if len(names)!=218:
        raise ValueError("Need 218 expected CORNE shot filenames")
    ordered=sorted(names,key=lambda s:sha256(s.encode()).digest())
    used=set(ordered[:18]+ordered[80:84])|{n for pair in previous for n in pair}
    if len(used)!=90 or not used<=names:
        raise ValueError("Unexpected overlap or input drift")
    selected=sorted(names-used,key=lambda n:sha256(("robust-B-v1:"+n).encode()).digest())[:120]
    rows=[]
    for i in range(40):
        triple=selected[3*i:3*i+3]
        seed=int.from_bytes(sha256(("robust-B-seed:"+":".join(triple)).encode()).digest()[:8],"little")
        rows.append(dict(scene=f"R_{i:04d}",split="validation" if i<8 else "confirmation",
                         ids=triple,seed=seed,cell=i%8,moving_panel=bool(i&1),
                         variable_light=bool(i&2),strong=bool(i&4)))
    return dict(previous_ids=sorted(used),reserved=rows)

def u8(a):
    return np.rint(a).clip(0,255).astype(np.uint8)

def load_sources(corne, case):
    a,b,c=case["ids"]
    names=[corne/"bg"/a,corne/"bg"/b,corne/"shot"/c,corne/"mask_sam"/c]
    with Image.open(names[0]) as img,Image.open(names[1]) as panel:
        background=np.asarray(ImageOps.fit(img.convert("RGB"),(288,208),method=Image.Resampling.BILINEAR))
        plate=np.asarray(ImageOps.fit(panel.convert("RGB"),(90,108),method=Image.Resampling.BILINEAR))
    with Image.open(names[2]) as pic,Image.open(names[3]) as seg:
        region=seg.convert("L").point(lambda v:255 if v>127 else 0)
        box=region.getbbox()
        if box is None or pic.size!=region.size:
            raise ValueError("Need a nonempty aligned object")
        w,h=box[2]-box[0],box[3]-box[1]
        scale=min(62/w,80/h)
        size=(max(1,round(w*scale)),max(1,round(h*scale)))
        cut=np.asarray(pic.convert("RGB").crop(box).resize(size,Image.Resampling.BILINEAR))
        inside=np.asarray(region.crop(box).resize(size,Image.Resampling.NEAREST))>127
        if not inside.any():
            raise ValueError("Degenerate foreground")
    hashes={p.relative_to(corne).as_posix():sha256(p.read_bytes()).hexdigest() for p in names}
    return (background,plate,cut,inside),hashes

def render(sources,case):
    """The reference contains lighting, but not the object or its shadow."""
    background,plate,cut,inside=sources
    n,m=inside.shape
    s=np.random.default_rng(case["seed"])
    sign=int(s.choice([-1,1]))
    step=int(s.choice([-1,1]))
    phi=float(s.uniform(-np.pi,np.pi))
    yy,xx=np.indices((H,W))
    raw,truth,ref,poses=[],[],[],[]
    for t in range(T):
        u=(t-8)/8
        # Pixel p in camera frame t maps to p + pose[t] in the static world.
        j,i=round(4*np.sin(np.pi*u+phi)),round(13*u*sign)
        poses.append((j,i))
        bg=background[24+j:24+j+H,24+i:24+i+W].copy()
        dy,dx=(round(9*u),round(33*np.sin(2.2*u+phi))) if case["moving_panel"] else (0,0)
        y,x=26-j+dy,75-i+dx
        bg[y:y+108,x:x+90]=plate
        if case["variable_light"]:
            light=.62+.48*np.exp(-((xx-120-74*u)**2/(82.**2)+(yy-73)**2/(119.**2)))
            bg=u8(bg*light[...,None])
        mask=np.zeros((H,W),bool)
        y=round((H-n)/2+13*np.sin(3.4*u+phi))
        x=round((W-m)/2+69*u*step)
        mask[y:y+n,x:x+m]=inside
        observed=bg.copy()
        if case["variable_light"]:
            # The cast shadow is visible outside the supplied object footprint.
            shadow=np.zeros((H,W),float)
            shadow[6:,19:]=mask[:-6,:-19]
            observed=u8(bg*(1.-.47*gaussian_filter(shadow,3.1))[...,None])
        observed[mask]=cut[inside]
        raw.append(observed)
        truth.append(mask)
        ref.append(bg)
    return np.stack(raw),np.stack(truth),np.stack(ref),np.array(poses,dtype=int)

def supplied(truth,mode):
    if mode=="exact":return truth.copy()
    operator={"eroded":binary_erosion,"dilated":binary_dilation}[mode]
    return operator(truth, structure=np.ones((1,5,5),bool))

def make_baseline(raw,truth,mask,poses,strong):
    """Read donors only where BOTH the target and supplied exclusion are absent."""
    tmax,h,w=truth.shape
    visible=~(truth|mask)
    out=raw.copy()
    counts=dict(spatial_grid=0,temporal_samples=0,no_temporal_support=0)
    for t in range(tmax):
        if not visible[t].any():raise ValueError("No spatial donor")
        sy,sx=distance_transform_edt(~visible[t],return_distances=False,return_indices=True)
        if not visible[t,sy,sx].all():
            raise AssertionError("Invalid spatial donor")
        counts["spatial_grid"]+=sy.size
        fill=gaussian_filter(raw[t,sy,sx].astype(np.float32),(1.65,1.65,0.))
        y,x=np.where(mask[t])
        if strong:
            rgb=np.zeros((len(y),3),float)
            weight=np.zeros(len(y),float)
            for direction in (-1,1):
                missing=np.ones(len(y),bool)
                for k in range(t+direction,tmax if direction>0 else -1,direction):
                    dy,dx=poses[t]-poses[k]
                    qy,qx=y+dy,x+dx
                    ids=np.flatnonzero(missing&(qy>=0)&(qy<h)&(qx>=0)&(qx<w))
                    ids=ids[visible[k,qy[ids],qx[ids]]]
                    if not len(ids):continue
                    if truth[k,qy[ids],qx[ids]].any() or mask[k,qy[ids],qx[ids]].any():
                        raise AssertionError("Invalid temporal donor")
                    wgt=1./abs(k-t)
                    rgb[ids]+=wgt*raw[k,qy[ids],qx[ids]].astype(float)
                    weight[ids]+=wgt
                    missing[ids]=False
                    counts["temporal_samples"]+=int(len(ids))
                    if not missing.any():break
            seen=weight>0
            fill[y[seen],x[seen]]=rgb[seen]/weight[seen,None]
            counts["no_temporal_support"]+=int((~seen).sum())
        out[t,y,x]=u8(fill[y,x])
    if not np.array_equal(out[~mask],raw[~mask]):
        raise AssertionError("Exterior changed")
    return out,counts

def build(corne,case):
    sources,files=load_sources(corne,case)
    raw,truth,ref,poses=render(sources,case)
    for mode in MODES:
        mask=supplied(truth,mode)
        baseline,audit=make_baseline(raw,truth,mask,poses,case["strong"])
        meta=dict(source_sha256=files,donor_counts=audit,
                  raw_sha256=checksum(raw),mask_sha256=checksum(mask),
                  baseline_sha256=checksum(baseline),truth_sha256=checksum(truth),
                  reference_sha256=checksum(ref))
        yield mode,dict(raw=raw,mask=mask,baseline=baseline,truth=truth,reference=ref,
                        frames=np.arange(T),meta=meta)

def generate(corne,split="validation"):
    # Confirmation access is intentionally disabled until the second lock.
    if split!="validation": raise ValueError("Only public Study B development is open")
    cases=json.loads(Path(__file__).with_name("sources.json").read_bytes())["reserved"]
    for i in SPLITS[split]:
        for mode,data in build(Path(corne),cases[i]):
            yield cases[i]["scene"],mode,data
