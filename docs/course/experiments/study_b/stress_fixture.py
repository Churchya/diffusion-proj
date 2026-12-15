"""Asset-free Study C: fractional pan, local bending, shadow, hard cut."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

SEEDS = (691, 1291, 3079, 4951)
N, H, W, CUT = 19, 148, 226, 9
CONDITIONS = ("pan", "deform", "shadow", "cut")
FILLS = ("spatial", "camera", "perfect")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def texture(seed):
    """Procedural color, fine grain, slanted contours and discontinuities."""
    rng = np.random.default_rng(seed)
    height, width = H + 96, W + 96
    y, x = np.indices((height, width), dtype=float)
    field = np.full((height, width, 3), 126.)
    for sigma, intensity in ((12., 26.), (3.4, 12.), (.65, 8.)):
        noise = gaussian_filter(rng.normal(size=field.shape), (sigma, sigma, 0.))
        field += intensity * noise / noise.std(axis=(0,1),keepdims=True)
    psi = rng.uniform(-1.2, 1.2)
    a,b = x*np.cos(psi)+y*np.sin(psi), y*np.cos(psi)-x*np.sin(psi)
    stripes = 1. * ((a + 4*np.sin(.045*b)) % 31 < 3)
    checks = ((np.floor(a/43) + np.floor(b/37))%2) - .5
    ridges = 1. * ((b + 3*np.cos(.071*a)) % 67 < 1.8)
    field += stripes[...,None] * np.array([-62., -57., -43.])
    field += checks[...,None] * rng.uniform(-42., 42., size=3)
    field += ridges[...,None] * np.array([46., 55., 62.])
    return field.clip(0.,255.)


def render(seed, condition, swap=False):
    """Return observations and geometry. Reference is for scoring or the identity control only."""
    level = CONDITIONS.index(condition)
    require(not swap or condition=="cut", "Counterfactual needs a hard cut")
    rng = np.random.default_rng(seed+31)
    phase = rng.uniform(-np.pi,np.pi)
    direction = int(rng.choice([-1,1]))
    first = texture(seed+(70000 if swap else 0))
    second = texture(seed+50000) if condition=="cut" else None
    y,x = np.indices((H,W),dtype=float)
    observed, truth, ref, poses, shots = [], [], [], [], []
    for t in range(N):
        u = 2.*t/(N-1)-1.
        post = condition=="cut" and t >= CUT
        j = 3.17*np.sin(2.8*u+phase) + (6.24 if post else 0.)
        i = direction*10.78*u + 1.97*np.cos(3.83*u) - (8.4 if post else 0.)
        source = second if post else first
        a,b = y+j, x+i
        if level>=1:
            # Smooth local deformation in world coordinates, not a rigid second pan.
            mix = np.exp(-(((b-114.)/71.)**2 + ((a-81.)/52.)**2))
            a = a+mix*(4.28*np.sin(.043*b+4.3*u+phase))
            b = b+mix*(8.66*np.cos(.035*a-3.7*u+phase))
        coords = np.stack([a+48., b+48.])
        scene = u8(np.stack([map_coordinates(source[...,k],coords,order=1,
                          mode="nearest",prefilter=False) for k in range(3)], axis=-1))
        tx = x - (111. + 62.2*u + 7.4*np.cos(2.5*u+phase))
        ty = y - (75. + 13.7*np.sin(3.14*u+phase))
        mask = ((tx/17.5)**2+(ty/24.)**2 < 1.) | ((tx+4.)**2+(ty+24.)**2 < 12.6**2)
        mask |= (np.abs(tx-.28*ty)<8.1) & (ty>0.) & (ty<34.)
        frame = scene.copy()
        if level>=2:
            shadow = np.zeros((H,W))
            dx,dy = round(20.2+6.5*np.sin(3*u+phase)),11
            shadow[dy:,dx:] = mask[:-dy,:-dx]
            frame = u8(frame * (1.-.46*gaussian_filter(shadow, 3.65))[...,None])
        foreground = np.stack([165.+39.*np.sin(.39*ty), 96.+53.*np.cos(.25*tx),
                               54.+33.*np.cos(.31*ty+.4*tx)],axis=-1)
        frame[mask] = u8(foreground[mask])
        observed.append(frame)
        truth.append(mask)
        ref.append(scene)
        poses.append((j,i))
        shots.append(int(post))
    return np.stack(observed),np.stack(truth),np.stack(ref),np.array(poses),np.array(shots)


def spatial_fill(raw,mask):
    out = raw.copy()
    for frame, exclusion, result in zip(raw,mask,out):
        require(not exclusion.all(), "No visible source")
        y, x = distance_transform_edt(exclusion,return_distances=False,return_indices=True)
        require(not exclusion[y,x].any(),"Concealed spatial sample")
        smooth = gaussian_filter(frame[y,x].astype(np.float64),(2.15,2.15,0))
        result[exclusion] = u8(smooth[exclusion])
    return out


def bilinear(raw, mask, y, x, ids):
    height, width = mask.shape
    fy, fx = np.floor(y).astype(int), np.floor(x).astype(int)
    select = (fy>=0) & (fy<height-1) & (fx>=0) & (fx<width-1)
    ii = np.flatnonzero(select)
    a,b = fy[ii],fx[ii]
    bad = mask[a,b] | mask[a+1,b] | mask[a,b+1] | mask[a+1,b+1]
    ii = ii[~bad]
    a,b = fy[ii],fx[ii]
    dy,dx = (y[ii]-a)[:,None], (x[ii]-b)[:,None]
    mixed = np.zeros((len(ii),3))
    for sy,wy in ((0,1.-dy),(1,dy)):
        for sx,wx in ((0,1.-dx),(1,dx)):
            require(not mask[a+sy,b+sx].any(), "Bilinear footprint touched occlusion")
            mixed += wy * wx * raw[a+sy,b+sx]
    return ids[ii], mixed


def camera_fill(raw,mask,poses,shots,spatial):
    out = spatial.copy()
    samples, missing = 0, 0
    for t in range(len(raw)):
        y,x = np.where(mask[t])
        rgb, w = np.zeros((len(y),3)), np.zeros(len(y))
        for d in (-1,1):
            pending = np.ones(len(y),bool)
            for k in range(t+d, len(raw) if d>0 else -1,d):
                if shots[t]!=shots[k] or not pending.any():
                    break
                ids = np.flatnonzero(pending)
                dy,dx = poses[t]-poses[k]
                accepted,z = bilinear(raw[k],mask[k],y[ids]+dy,x[ids]+dx,ids)
                weight = 1./abs(t-k)
                rgb[accepted] += weight*z
                w[accepted] += weight
                pending[accepted] = False
                samples += len(accepted)
        ok = w > 0
        out[t,y[ok],x[ok]] = u8(rgb[ok]/w[ok,None])
        missing += int((~ok).sum())
    return out, dict(valid_donors=samples, taps=4*samples, spatial_fallback=missing)


def generate():
    for seed in SEEDS:
        for condition in CONDITIONS:
            raw,mask,ref,poses,shots = render(seed,condition)
            spatial = spatial_fill(raw,mask)
            cam,counts = camera_fill(raw,mask,poses,shots,spatial)
            perfect = raw.copy()
            perfect[mask] = ref[mask]  # intentional negative control, never a recovery baseline
            for label,fill in zip(FILLS,(spatial,cam,perfect)):
                require(np.array_equal(fill[~mask],raw[~mask]), "Modified exterior")
                yield seed,condition,label,raw,mask,fill,ref,counts if label=="camera" else None
            if condition=="cut":
                alt,m,r,p,s = render(seed,condition,swap=True)
                changed,audit = camera_fill(alt,m,p,s,spatial_fill(alt,m))
                require(not np.array_equal(raw[:CUT],alt[:CUT]),"No counterfactual change")
                for orig,other in ((raw,alt),(mask,m),(cam,changed),(ref,r),(shots,s),(poses,p)):
                    require(np.array_equal(orig[CUT:],other[CUT:]),"Changed post-cut input")
                require(counts==audit,"Unexpected change in donor support")
                yield seed,condition,"swap",alt,m,changed,r,audit


def metadata(item):
    seed,condition,fill,raw,mask,b,ref,audit = item
    return dict(seed=seed, condition=condition, fill=fill, raw=digest(raw), mask=digest(mask),
                erasure=digest(b), reference=digest(ref), donors=audit)


if __name__ == "__main__":
    path = Path(__file__).with_name("procedural_inputs.json")
    meta = [metadata(item) for item in generate()]
    require(len(meta)==52,"Unexpected number of controls")
    if path.exists():
        require(meta==json.loads(path.read_bytes()),"Synthetic input mismatch")
    else:
        with path.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(meta,f,separators=(",",":"))
            f.write("\n")
    print("Verified",len(meta),"procedural inputs",sha256(path.read_bytes()).hexdigest())
