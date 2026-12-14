"""Procedural safety checks: no CORNE or archive data is used here.

These scenes stress false-positive masks and illumination. The synthetic
eraser is controlled degradation of a known surface, including an oracle
identity control. It is not actual diffusion or evidence of transfer.
"""
import json
from pathlib import Path
from importlib import import_module
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
from paired_study import measure


def u8(arr):
    return np.rint(arr).clip(0,255).astype(np.uint8)


def field(seed, height, width):
    y, x = np.indices((height, width))
    rng = np.random.default_rng(seed)
    noise = gaussian_filter(rng.normal(size=(height,width)), 1.0)
    center = 151 + 18*np.cos(x*.15) + 13*np.cos(y*.13) + noise*29
    wall = np.stack([center+5,center,center-5],axis=2)
    wall[np.abs(x-108)<2] = [38,49,51]
    wall[np.abs(y-89)<2] = [46,57,52]
    board = (x>50)&(x<96)&(y>30)&(y<104)
    wall[board] = [155,36,30]
    wall[(x>56)&(x<87)&(y>32)&(y<102)&(y%12<3)] = [230,213,188]
    wall[(x>55)&(x<66)&(y>69)&(y<78)] = [225,195,170]
    return u8(wall)


def build(kind, seed=1047, count=13):
    rng = np.random.default_rng(seed)
    h, w = 112, 168
    wall = field(seed, h+20, w+20)
    y,x = np.indices((h,w), dtype=np.float32)
    src,old,ref,mask,actual=[],[],[],[],[]
    for t in range(count):
        u=2.*t/(count-1)-1.
        tick = u if kind!='permanent' else 0.
        sy, sx = (y-56)*(1+.02*tick)+66+2*tick, (x-84)*(1+.02*tick)+94+4.1*tick
        bg = np.stack([map_coordinates(ch,(sy,sx),order=1,mode="nearest")
                  for ch in wall.transpose(2,0,1)],axis=2).astype(np.float32)
        if kind in ('moving_light','combined'):
            lum = np.clip(1.1-((x-79-31*tick)/82)**2-((y-56)/108)**2,.20,1.)
            bg *= lum[:,:,None]
        center = 77 + 50.*tick
        dx = x-center
        m = (dx**2/17**2+(y-66)**2/36**2<1.) | ((dx-3)**2+(y-24)**2<10**2)
        shape = ((dx+27-8*np.cos(u*5))**2/22**2+(y-59)**2/46**2)<1.
        scene = bg.copy()
        if kind in ('unmarked','combined','moving_light'):
            scene[shape] *= .46
        color = np.array([40,57,69])+rng.normal(0.,3.,size=bg.shape)
        obs=scene.copy()
        obs[m] = color[m]
        obs[m] = obs[m]*.55+[115.,0.,0.]
        b = bg.copy()
        if kind =='unmarked':
            b[~m]=scene[~m]
        if kind =='combined':
            b[~m] = (.82*bg+.18*scene)[~m]
        if kind in ('natural_red','moving_light','fixed_shadow','clean_ghost','combined','unmarked'):
            # Lower quality in the true object area, untouched far away.
            strength = .26 if kind in ('natural_red','clean_ghost','combined') else .03
            b[m] = (1.-strength)*bg[m]+strength*color[m]+rng.normal(0,2,size=b[m].shape)
        if kind=='blur':
            b[m]=gaussian_filter(bg,(3,3,0))[m]
        if kind=='permanent':
            b[m] = rng.integers(30,180,size=b[m].shape)
        if kind in ('natural_red','perfect','combined'):
            # Sensor noise and color-decoding disagreements around red edges.
            edged = np.abs(gaussian_filter(bg,(1.2,1.2,0))-bg)
            obs += rng.normal(0,1.5,size=bg.shape)+.29*edged
            if kind != 'perfect':
                b[~m]+=rng.normal(0,1.8,size=b[~m].shape)
        rr,gg,bb = obs.transpose(2,0,1)
        inferred = m.copy()
        if kind in ('natural_red','perfect','combined'):
            inferred |= (rr>102)&(rr-gg>64)&(rr-bb>64)
        src.append(u8(obs));old.append(u8(b));ref.append(u8(bg))
        mask.append(inferred); actual.append(m)
    return tuple(np.stack(v) for v in (src,mask,old,actual,ref))


def run(keys,path):
    methods={k:import_module(k).recover for k in keys}
    rows=[]
    for kind in ['natural_red','moving_light','unmarked','clean_ghost','combined','blur','perfect','permanent']:
        for seed in (1047, 1145):
            a,m,b,occ,g = build(kind,seed)
            changes = {'B':(b,np.zeros_like(m))}
            for k,fn in methods.items():
                changes[k]=fn(a,m,b)
            row={'kind':kind,'seed':seed}
            wrong=m&~occ
            for k,(p,u) in changes.items():
                err=np.abs(p.astype(np.int16)-g)
                q,tr=measure(p,g,m,u,b,np.arange(len(m)))
                if k=='B': baseline=tr['l1']
                d=(tr['l1']-baseline)/np.maximum(1,3*m.sum(axis=(1,2)))
                q.update(occ_mae=float(err[occ].mean()),false_positive_mae=float(err[wrong].mean()) if wrong.any() else None,
                         peak_regression=float(d.max()),frames_worse_one=int(np.sum(d>1.)))
                row[k]=q
            rows.append(row)
            print(kind,seed,' '.join(f"{k} {v['mae']:.3f}/{v['temporal']:.3f}/{v['peak_regression']:.3f}"
                  for k,v in row.items() if isinstance(v,dict)),flush=True)
            Path(path).write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    import sys
    run(sys.argv[2:],sys.argv[1])

