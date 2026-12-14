"""Stress test: when the background has a moving plane.

Standalone excerpt adapted from the donor team's witness_lab.py::simulate,
SHA256 a83443d35e2c37e28ce8d6d6639a771b3b96053c872d78fecda0ec580cd264e5.
Doorway mode only. We verified all B/G/W RGB hashes against the original
generator. These procedural, 17-frame controls are not PROVE-M videos.

The fallback receives ideal integer camera alignment but only interpolates
visible observations. It does not have hidden background colors or motion
of the second plane. Neither candidate receives alignment metadata.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from run_candidate import load_fn
from paired_study import measure
from scipy.ndimage import gaussian_filter, distance_transform_edt

PINS = {"guarded_residual":"8966951a674156996deb2838eeaa4061680f53ce7c11e3c2c670c4af0f40eb3d",
        "witness_residual":"464b0f264db5884b95d3dc5433d4e15bd646782ba763c3f5dfd60f59521266b5"}


def _interpolate(source, blocked):
    """Estimate missing RGB in a registered stack using nearest visible times."""
    times = np.arange(len(source))[:, None, None]
    prev = np.maximum.accumulate(np.where(blocked, -10000, times), axis=0)
    after = np.minimum.accumulate(np.where(blocked, 10000, times)[::-1], axis=0)[::-1]
    ask, y, x = np.where(blocked)
    stack = [prev[ask,y,x], after[ask,y,x]]
    colors = np.zeros((len(y), 3), np.float32)
    weights = np.zeros((len(y), 1), np.float32)
    for index in stack:
        ok = (index >= 0) & (index < len(source))
        w = 1 / np.abs(index[ok] - ask[ok])[:, None]
        colors[ok] += source[index[ok], y[ok], x[ok]] * w
        weights[ok] += w
    result = source.copy()
    has = weights[:,0] > 0
    result[ask[has],y[has],x[has]] = colors[has]/weights[has]
    for t in np.unique(ask[~has]):
        sel = (ask == t) & ~has
        iy, ix = distance_transform_edt(blocked[t], return_distances=False, return_indices=True)
        result[t,y[sel],x[sel]] = source[t,iy[y[sel],x[sel]],ix[y[sel],x[sel]]]
    return result


def _doorway(seed):
    rng = np.random.default_rng(seed)
    n, h, w, pad = 17, 128, 208, 12
    rows, cols = h + 2*pad, w + 2*pad
    y, x = np.mgrid[:rows,:cols].astype(np.float32)
    y -= pad
    x -= pad
    texture = gaussian_filter(rng.normal(size=(rows,cols)), .93) * 33
    angle = rng.uniform(0, np.pi)
    freq = rng.uniform(.15, .31)
    base = 134 + texture + 18*np.sin(x*.07 + y*.04 + angle)
    base += 43*((x+3 > w/2) & (x-4 < w/2)) + 32*(np.mod(y,25)<3)
    rgb = np.stack([base*.89, base*.96, base*1.08], axis=2)
    ref, obs, blocked, crops = [], [], [], []
    for t in range(n):
        relative = (t-8)/8
        phase = relative * np.pi + angle
        p = x - (102+58*relative)
        q = y - (62+5*np.sin(phase))
        m = (p/14)**2 + (q/36)**2 < 1
        offset = round((t-8)*.7), round((t-8)*1.09)
        i, j = offset
        crops.append(np.s_[pad+i:pad+i+h, pad+j:pad+j+w])
        scene = rgb.copy()
        edge = 95 + 10*relative
        insert = 113 + 32*np.sin((x-10*relative)*freq+y*.05) + 4*np.cos(y*.76)
        plane = np.stack((insert*.9,insert*1.20,insert),axis=2)
        region = ((x<edge) & (x>edge-75))[:, :, None]
        scene = np.where(region, plane, scene)
        pixels = np.clip(scene, 0, 255)
        measurement = pixels + rng.normal(0, 2, scene.shape)
        crop_available = np.zeros_like(m)
        crop_available[crops[-1]] = True
        unavailable = m | ~crop_available
        measurement[unavailable] = [221, 26, 39]
        ref.append(pixels)
        obs.append(np.clip(np.rint(measurement), 0,255))
        blocked.append(unavailable)
    obs, blocked = np.asarray(obs),np.asarray(blocked)
    prior = _interpolate(obs, blocked)
    prior = np.stack([gaussian_filter(a,(.68,.68,0)) for a in prior])
    prior[~blocked] = obs[~blocked]

    def valid(frames):
        return np.array([frame[crop] for frame,crop in zip(frames,crops)])

    return dict(overlay=np.uint8(valid(obs)), mask=valid(blocked),
                baseline=np.uint8(np.rint(valid(prior))),
                reference=np.uint8(np.rint(valid(ref))), frames=np.arange(n))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    recipe=sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    methods={key:load_fn(Path(__file__).with_name(key+".py"), "recover", pin) for key,pin in PINS.items()}
    rows=[]
    for seed in (1741,3163,5801):
        d=_doorway(seed)
        src,m,b = d["overlay"],d["mask"],d["baseline"]
        for a in (src,m,b):
            a.setflags(write=False)
        predictions={"B": (b,np.zeros_like(m))}
        for k,fn in methods.items():
            predictions[k]=fn(src,m,b)
        row=dict(seed=seed, frames=len(m), mask_pixels=int(m.sum()))
        for k,(image,used) in predictions.items():
            np.testing.assert_array_equal(used,(image!=b).any(axis=-1))
            assert not used[~m].any()
            q,tr=measure(image,d["reference"],m,used,b,d["frames"])
            if k=="B":
                base=tr["l1"]
            delta=tr["l1"]-base
            # Independent direct masked and temporal scorers.
            e=image.astype(np.int16)-d["reference"]
            assert np.abs(e[m]).mean()==q["mae"]
            assert np.abs(np.diff(e,axis=0)[m[1:]&m[:-1]]).mean()==q["temporal"]
            q.update(worse=int((delta>0).sum()),worse_over_one=int((delta>3*m.sum(axis=(1,2))).sum()),
                    prediction_sha256=sha256(image.tobytes()).hexdigest())
            row[k]=q
        print(row,flush=True);rows.append(row)
    args.out.write_text(json.dumps(dict(recipe=recipe,pins=PINS,rows=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
