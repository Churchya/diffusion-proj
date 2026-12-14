"""Deterministic motion controls with known masks. No diffusion inference here.

Construct 13-frame controls from *different* CORNE photo pairs: a camera crop
from one background, plus an occluder cut from an unrelated input using its
object mask. The fallback sees only the occluded shot and the mask. It uses
a nearest-visible fill and optionally a simulated 20% color residue.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

EXTRA_DEV = frozenset({"000156.png","000141.png","000127.png","000123.png"})
SPLITS = {"validation":range(8), "confirmation":range(8,32), "permanent":range(32,34)}
MOTIONS = ("pan","zoom","parallax","limited")

def select(corne):
    names = sorted((p.name for p in (corne/"shot").glob("*.png")),
                   key=lambda p: sha256(p.encode()).digest())
    if len(names)!=218:
        raise ValueError("Require the original 218 CORNE input filenames")
    ordered=sorted(names[18:],key=lambda p:sha256(("diff-eval-3:"+p).encode()).digest())
    # Replace only confirmed extra dev overlaps using the next eligible item.
    candidates=iter(p for p in ordered[68:] if p not in EXTRA_DEV)
    chosen=[p if p not in EXTRA_DEV else next(candidates) for p in ordered[:68]]
    assert len(set(chosen))==68 and not set(chosen)&(set(names[:18])|EXTRA_DEV)
    return list(zip(chosen[::2],chosen[1::2]))

def load_object(corne, name):
    with Image.open(corne/"shot"/name) as im, Image.open(corne/"mask_sam"/name) as seg:
        region=seg.convert("L").point(lambda x: 255 if x>127 else 0)
        box=region.getbbox()
        if box is None or im.size!=region.size:
            raise ValueError("Need aligned image and nonempty mask")
        width,height=box[2]-box[0],box[3]-box[1]
        scale=min(82/width,100/height)
        target=(max(1,round(scale*width)),max(1,round(scale*height)))
        cut=np.asarray(im.convert("RGB").crop(box).resize(target,Image.Resampling.BILINEAR))
        fg=np.asarray(region.crop(box).resize(target,Image.Resampling.NEAREST))>127
        if not fg.any():
            raise ValueError("Downsampled object vanished")
    return cut,fg

def camera(bg,kind):
    y,x=np.indices((192,288),dtype=float)
    y-=95.5
    x-=143.5
    for i in range(13):
        u=i-6
        rotation=0.007*u if kind in ("zoom","parallax") else 0.
        z=1+.01*u if kind in ("zoom","parallax") else 1.
        dx,dy=(0.,0.) if kind=="permanent" else (2.8*u,-.9*u)
        sy=127.5+dy+z*(np.cos(rotation)*y+np.sin(rotation)*x)
        sx=175.5+dx+z*(np.cos(rotation)*x-np.sin(rotation)*y)
        if kind=="parallax":
            sx+=np.where(x < -3.5*u, 1.8*u,0)
        yield np.stack([map_coordinates(bg[...,c],(sy,sx),order=1,mode="nearest")
                        for c in range(3)],axis=2)

def fallback(observed,mask,opacity):
    # GT-free observational control. Filling precedes tint; no hidden pixel
    # at a masked location is ever queried.
    out=observed.copy()
    for j,m in enumerate(mask):
        iy,ix=distance_transform_edt(m,return_distances=False,return_indices=True)
        fill=observed[j,iy,ix].astype(np.float32)
        smooth=gaussian_filter(fill,(2.,2.,0.))
        out[j,m]=np.rint((1-opacity)*smooth[m]+opacity*observed[j,m]).clip(0,255).astype(np.uint8)
    return out

def construct(corne,source,distractor,index):
    with Image.open(corne/"bg"/source) as im:
        bg=np.asarray(ImageOps.fit(im.convert("RGB"),(352,256),method=Image.Resampling.BILINEAR))
    kind=MOTIONS[index%4] if index<32 else "permanent"
    cut,fg=load_object(corne,distractor)
    ref=np.stack(list(camera(bg,kind)))
    h,w=fg.shape
    observed=ref.copy()
    mask=np.zeros(ref.shape[:3],dtype=bool)
    for j in range(len(ref)):
        phase=(j-6)/6.
        speed=0 if kind=="permanent" else (8 if kind=="limited" else 90)
        x=round(144-w/2+phase*speed)
        y=round(96-h/2+(0 if kind=="permanent" else np.sin(j*.5)*8))
        mask[j,y:y+h,x:x+w]=fg
        observed[j,y:y+h,x:x+w][fg]=cut[fg]
    opacity=.20 if (index//4)%2 else 0.
    out=fallback(observed,mask,opacity)
    tint=observed.copy()
    tint[mask]=np.clip(.55*observed[mask].astype(np.float32)+[115.,0.,0.],0,255).astype(np.uint8)
    files=[corne/"bg"/source,corne/"shot"/distractor,corne/"mask_sam"/distractor]
    meta=dict(background=source,distractor=distractor,kind=kind,opacity=opacity,
              source_sha256={p.relative_to(corne).as_posix():sha256(p.read_bytes()).hexdigest() for p in files})
    return dict(overlay=tint,baseline=out,mask=mask,reference=ref,frames=np.arange(len(ref)),source=meta)

def generate(corne,split):
    pairs=select(corne)
    for i in SPLITS[split]:
        yield f"C_{i:04d}",construct(corne,*pairs[i],i)
