"""Independent synthetic controls. No OSOR results or real PROVE-M footage."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates

from paired_study import compare, METHODS


def build(path, kind):
    with Image.open(path) as photo:
        base = np.asarray(photo.convert("RGB").resize((352, 256), Image.Resampling.BILINEAR))
    y, x = np.indices((192, 288))
    y, x = y-96, x-144
    ref = []
    mask = np.zeros((9, 192, 288), dtype=bool)
    for i in range(9):
        tick = i-4
        theta = .005*tick if kind in ("zoom", "parallax") else 0
        z = 1 + .008*tick if theta else 1
        mx, my = (0, 0) if kind == "permanent" else (3*tick, -tick)
        sy = 128 + my + z * (np.cos(theta)*y + np.sin(theta)*x)
        sx = 176 + mx + z * (np.cos(theta)*x - np.sin(theta)*y)
        if kind == "parallax":
            # A closer left plane moves an additional 12 pixels over the shot.
            sx = sx + np.where(sx < 176 - 1.5*tick, 1.5*tick, 0)
        rgb = np.stack([map_coordinates(base[..., c], (sy, sx), order=1, mode="nearest")
                        for c in range(3)], axis=-1)
        ref.append(rgb)
        start = 120 if kind == "permanent" else 22 + 24*i
        mask[i, 55:138, start:start+42] = True
    ref = np.stack(ref)
    observed = ref.copy()
    observed[mask] = (191, 25, 20)
    fallback = observed.copy()
    for t in range(len(mask)):
        iy, ix = distance_transform_edt(mask[t], return_distances=False, return_indices=True)
        fallback[t] = observed[t, iy, ix]
    return dict(overlay=observed, baseline=fallback, reference=ref, mask=mask,
                frames=np.arange(len(mask)))


def run(shot):
    paths = sorted(shot.glob("*.png"), key=lambda p: sha256(p.name.encode()).digest())[5:18]
    if len(paths) != 13:
        raise RuntimeError("Need the project CORNE photo collection")
    rows = []
    for p, kind in zip(paths, ["pan"]*4 + ["zoom"]*4 + ["parallax"]*4 + ["permanent"]):
        r, _, _ = compare(build(p, kind), p.name)
        r.update(motion=kind, input_sha256=sha256(p.read_bytes()).hexdigest())
        rows.append(r)
    means = {}
    for kind in ("pan", "zoom", "parallax", "permanent"):
        means[kind] = {k: float(np.mean([r[k]["mae"] for r in rows if r["motion"] == kind]))
                       for k in METHODS}
    better = sum(means[m]["V2"] for m in ("zoom", "parallax")) <= sum(
        means[m]["V1"] for m in ("zoom", "parallax"))
    permanent = rows[-1]["V2"]
    abstain = permanent["coverage"] == 0 and permanent["worse"] + permanent["better"] == 0
    unchanged = all(row["V2"]["outside_channels"] == 0 for row in rows)
    return dict(scope="Synthetic crops only. B=nearest visible pixel, not OSOR.",
                means=means, better_or_equal_nonpan=better,
                permanent_fallback=abstain, unchanged_outside=unchanged,
                passed=better and abstain and unchanged, records=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shot", type=Path, required=True)
    print(json.dumps(run(cli.parse_args().shot), indent=2, allow_nan=False))
