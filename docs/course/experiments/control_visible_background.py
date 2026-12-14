"""Synthetic camera and occlusion sanity check. Not a video model benchmark.

A source photo becomes a panning scene; artificial rectangles occlude it.
The algorithm gets corrupted RGB, masks and a simple masked mean fallback.
The reference is never passed to retrieval or used to choose thresholds.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image

from visible_background import recover_visible_background


def control(photo):
    # This synthetic scene uses a CORNE input photo, not its clean reference.
    with Image.open(photo) as p:
        base = np.asarray(p.convert("RGB").resize((312, 216), Image.Resampling.BILINEAR))
    paths = [(4, 4), (6, 7), (9, 12), (16, 9), (21, 5), (19, 12), (15, 17), (8, 16), (2, 20)]
    ref = np.stack([base[y:y+192, x:x+288] for x,y in paths])
    mask = np.zeros(ref.shape[:3], dtype=bool)
    for t in range(len(paths)):
        mask[t, 62:116, 24+24*t:57+24*t] = True
    source = ref.copy()
    source[mask] = [160, 10, 10]
    baseline = source.copy()
    for t in range(len(paths)):
        window = np.zeros(mask.shape[1:], dtype=bool)
        window[54:124, 16+24*t:65+24*t] = True
        baseline[t, mask[t]] = source[t, window & ~mask[t]].mean(axis=0).round()

    restored, used = recover_visible_background(source, mask, baseline)
    coverage = used.sum() / mask.sum()
    before = np.abs(baseline[mask].astype(float) - ref[mask]).mean()
    after = np.abs(restored[mask].astype(float) - ref[mask]).mean()
    outside_changes = np.count_nonzero(restored[~mask] != baseline[~mask])
    passed = coverage >= 0.6 and after <= 0.5 * before and not outside_changes
    return dict(input=photo.name, coverage=round(float(coverage),4),
                fallback_mae=round(float(before),4), retrieval_mae=round(float(after),4),
                outside_changes=int(outside_changes), passed=bool(passed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shot", type=Path, required=True, help="Path to assets/corne/shot")
    args = p.parse_args()
    selected = sorted(args.shot.glob("*.png"), key=lambda f: sha256(f.name.encode()).digest())[:5]
    if len(selected) != 5:
        raise SystemExit("Expected at least 5 photo inputs")
    rows = [control(photo) for photo in selected]
    print(json.dumps({"warning":"Synthetic translated crops, no OSOR; not PROVE-M.", "rows":rows}, indent=2))
    raise SystemExit(0 if all(row["passed"] for row in rows) else 1)
