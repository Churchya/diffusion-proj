"""Audit the report's lossless FFmpeg crops against validated pre-encode evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
VIEWS = [(43, 60, 220, 0, 400), (58, 40, 95, 375, 320), (76, 40, 28, 268, 368)]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def audit(root):
    with (HERE.parents[2]/"evaluation/scores.csv").open(encoding="utf-8") as stream:
        scores = {(d["clip"], d["mode"]): d for d in csv.DictReader(stream)}
    cases = []
    for i, t, x, y, r in VIEWS:
        clip = f"M_{i:04d}"
        p = root / clip
        raw = json.loads((p/"verified.json").read_text(encoding="utf-8"))
        hashes = raw["full_81_rgb_sha256"]
        check(all(scores[clip,m]["rgb_sha256"] == h for m,h in hashes.items()), clip)
        vals = next(f for f in raw["per_frame"] if f["frame"] == t)
        case = dict(clip=clip, t=t, xywh=[x,y,r,r], rgb_sha256=hashes, support=raw["recovery"],
                    frame=vals, crops={})
        frames = {}
        for panel in ["input", "upstream", "internal", "coherent", "gt"]:
            name = f"{i}-{panel}.png"
            image = np.asarray(Image.open(HERE/name))
            original = np.asarray(Image.open(p/f"f{t}-{panel}.png"))
            check(np.array_equal(image, original[y:y+r, x:x+r]), name)
            frames[panel] = original.astype(np.int16)
            case["crops"][name] = hashlib.sha256((HERE/name).read_bytes()).hexdigest()
        mask = np.asarray(Image.open(p/f"f{t}-mask.png")) > 127
        check(mask.sum() == vals["mask_pixels"], clip+" mask")
        for m in ("upstream", "internal", "coherent"):
            mae = np.abs(frames[m] - frames["gt"])[mask].mean()
            check(abs(mae - vals[m]) < 1e-9, clip+" "+m)
        cases.append(case)
    return cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    evidence = audit(args.source)
    dest = HERE/"manifest.json"
    if args.write:
        dest.write_text(json.dumps(evidence, indent=2, sort_keys=True)+"\n", encoding="utf-8", newline="\n")
    check(evidence == json.loads(dest.read_text(encoding="utf-8")), "Manifest drift")
    print("All 15 crops match the source pixels; nine frame-level mask MAEs match the runs.")
