"""Factorial *final-blend* ablation of SHA-pinned SATR-G, on dev only.

The common visibility and risk gates, alignment, mask and candidate centers
never change. These tests switch each blend term on or off; they do NOT
remove its upstream role in shared confidence gates or registration.
Read the final blend inputs from the frozen Python function in this thread
without rewriting its source or changing any locals. Only M8/M17 and the eight validation controls are permitted here.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import inspect
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from archived_clips import DEV, decode
from check_visible_background import _red
from control_sequences import generate
from paired_study import measure


PIN = "8966951a674156996deb2838eeaa4061680f53ce7c11e3c2c670c4af0f40eb3d"
NAMES = ("B", "D", "K", "DK", "V", "DV", "KV", "DKV")


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen_function():
    from run_candidate import load_fn
    path = Path(__file__).with_name("guarded_residual.py")
    if digest(path) != PIN:
        raise ValueError("Guarded source SHA changed")
    return load_fn(path, "recover", PIN)


def replay(fn, inputs):
    """Observe only pinned recover's final blend and reconstruct all subsets."""
    if sys.gettrace() is not None:
        raise RuntimeError("Run as a standalone process, not under a debugger")
    raw, mask, b = inputs
    images = [b] + [b.copy() for _ in range(7)]
    # Record pre-rounding weights for mechanism diagnostics only.
    sums = np.zeros(3)
    maps = np.zeros((*mask.shape[1:], 3), np.float32)
    seen = set()
    lines, start = inspect.getsourcelines(fn)
    where, = [start + i for i, line in enumerate(lines)
              if line.strip().startswith("out[t,y,x] = np.clip(")]

    def on_blend(z):
        t, y, x = z["t"], z["y"], z["x"]
        if t in seen:
            raise AssertionError("Blend repeated")
        seen.add(t)
        base, d, k, v = z["base"], .6*z["stable"], z["k"], z["v"]
        factors = np.stack((d*(1-k)*(1-v), k*(1-v), v), axis=1)
        if factors.min() < -1e-5 or factors.sum(axis=1).max() > 1.00001:
            raise AssertionError("Invalid gate mass")
        sums[:] += factors.sum(axis=0, dtype=np.float64)
        if t == 60:
            maps[y, x] = factors
        for i in range(1, 8):
            pred = base.copy()
            if i & 1:
                pred = base + d[:, None]*(z["denoise"]-base)
            if i & 2:
                pred += k[:, None]*(z["kept"]-pred)
            if i & 4:
                pred += v[:, None]*(z["center"]-pred)
            images[i][t,y,x] = np.clip(np.rint(pred), 0, 255).astype(np.uint8)

    def localized(frame, event, arg):
        if event == "line" and frame.f_lineno == where:
            on_blend(frame.f_locals)
        return localized

    def watch(frame, event, arg):
        if event == "call" and frame.f_code is fn.__code__:
            return localized

    for arr in inputs:
        arr.setflags(write=False)
    try:
        sys.settrace(watch)
        out, used = fn(*inputs)
    finally:
        sys.settrace(None)
    np.testing.assert_array_equal(out, images[7])
    np.testing.assert_array_equal(used, (out!=b).any(axis=3))
    return images, (sums/max(1,mask.sum())).tolist(), maps


def score(images, data, mask):
    base = data["baseline"]
    counts = mask.sum(axis=(1,2))
    result = {}
    for key, pixels in zip(NAMES, images):
        changed = (pixels != base).any(axis=3)
        q, tr = measure(pixels, data["reference"], mask, changed, base, data["frames"])
        if q["outside_channels"]:
            raise AssertionError("Unmasked change")
        if key == "B":
            first = tr["l1"]
        delta = tr["l1"]-first
        q.update(better=int(np.count_nonzero(delta<0)),
                 tied=int(np.count_nonzero((delta==0)&(counts>0))),
                 worse=int(np.count_nonzero(delta>0)),
                 worse_over_one=int(np.count_nonzero(delta>3*counts)))
        result[key] = q
    return result


def summarize(rows):
    def mean(key, field):
        return float(np.mean([r["terms"][key][field] for r in rows]))
    def total(key, field):
        return sum(r["terms"][key][field] for r in rows)
    means = {}
    for k in NAMES:
        q = {v:mean(k,v) for v in ("mae", "temporal", "coverage")}
        q.update({v:total(k,v) for v in ("better", "tied", "worse",
                                          "worse_over_one", "outside_channels")})
        means[k] = q
    # Average each branch's incremental gain over all 3! insertion orders,
    # reapplying the fixed D -> K -> V compositing priority to each subset.
    allocations = {}
    for metric in ("mae", "temporal"):
        phi = dict.fromkeys("DKV", 0.)
        for order in itertools.permutations((1,2,4)):
            state = 0
            for i in order:
                phi[NAMES[i]] += (means[NAMES[state]][metric] -
                                  means[NAMES[state|i]][metric])/6.
                state |= i
        assert abs(sum(phi.values())-(means["B"][metric]-means["DKV"][metric])) < 1.e-7
        allocations[metric] = phi
    return dict(mean=means, allocated_gain=allocations)


def main():
    p = ArgumentParser()
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--corne", type=Path, required=True)
    p.add_argument("--dev-manifest", type=Path, required=True)
    p.add_argument("--validation-manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if tuple(DEV) != (8, 17):
        raise ValueError("Development IDs changed")
    a.out.mkdir(exist_ok=False, parents=True)
    fn = frozen_function()
    for split, manifest in (("dev",a.dev_manifest), ("validation",a.validation_manifest)):
        frozen = json.loads(manifest.read_text(encoding="utf-8"))
        if frozen["sha256"] != PIN or frozen["split"] != split:
            raise ValueError("Incorrect frozen manifest")
        expected = {v["clip"]:v["prediction_sha256"] for v in frozen["records"]}
        if split == "dev":
            seq = ((f"M_{i:04d}", decode(a.examples,i)) for i in DEV)
        else:
            seq = generate(a.corne, "validation")
        rows = []
        for name, data in seq:
            mask = data["mask"] if "mask" in data else _red(data["overlay"])
            images, mass, maps = replay(fn, (data["overlay"],mask,data["baseline"]))
            key = sha256(images[7].tobytes()).hexdigest()
            if key != expected[name]:
                raise ValueError(f"Mismatch with frozen full-run output for {name}")
            metrics = score(images, data, mask)
            if split == "dev":
                np.savez_compressed(a.out/(name+"-f60.npz"),
                                   gate_mass=maps, mask=mask[60], pred=images[7][60])
            rows.append(dict(clip=name, prediction_sha256=key,
                             mass=dict(zip("DKV",mass)), terms=metrics))
            print(name, *(f"{k}:{metrics[k]['mae']:.3f}" for k in NAMES), flush=True)
            del images, data
        if set(expected) != {row["clip"] for row in rows}:
            raise ValueError("Clip list mismatch")
        result = dict(split=split, sha256=PIN, script=digest(Path(__file__)),
                      verified=len(rows), records=rows, summary=summarize(rows))
        (a.out/(split+".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(json.dumps(result["summary"]["allocated_gain"]), flush=True)


if __name__ == "__main__":
    main()

