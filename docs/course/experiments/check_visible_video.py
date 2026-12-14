"""Fixed two-video compressed proxy evaluation. NOT original PROVE-M metrics.

Under aa291785 the repository has a 2x3 montage at 1368x512; each panel is
456x256. Extract input/ours/GT after stripping the top 33 label rows. Inputs
are compressed and tinted. The red heuristic is not the real binary mask.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

CLIPS = {"M_0008": "726306ab3ea1c03247777b3b1574cc7cd8ecee24",
         "M_0017": "c60e93fb29b541e6592a3e62e9d9496ab4be25b1"}


def decode(path):
    """Only decode the exact archived files. No model, network or GT alignment."""
    name = path.name.removesuffix("_compare.mp4")
    b = path.read_bytes()
    digest = hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
    if digest != CLIPS.get(name):
        raise ValueError("Expected an unchanged aa291785 comparison montage")
    del b
    version = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    pixels = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
        "-map", "0:v:0", "-frames:v", "82", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    grid = np.frombuffer(pixels, dtype=np.uint8).reshape(81, 512, 1368, 3)
    return dict(
        overlay=grid[:, 33:256, 0:456].copy(),
        baseline=grid[:, 289:512, 456:912].copy(),
        gt=grid[:, 289:512, 912:1368].copy(),
        name=name, version=version, digest=digest,
    )


def score(cache):
    from check_visible_background import _red
    from visible_background import recover_visible_background
    name = str(cache["name"])
    if str(cache["digest"]) != CLIPS.get(name):
        raise ValueError("Unexpected clip")
    src = np.array(cache["overlay"], copy=True)
    old = np.array(cache["baseline"], copy=True)
    if src.shape != (81, 223, 456, 3) or old.shape != src.shape:
        raise ValueError("Unexpected cached data shape")
    mask = _red(src)
    new, used = recover_visible_background(src, mask, old)
    # GT first read here, after making all decisions.
    gt = cache["gt"]
    if gt.shape != src.shape:
        raise ValueError("Reference shape mismatch")
    outside = int(np.count_nonzero(new[~mask] != old[~mask]))
    count = mask.sum(axis=(1, 2))
    changed = used.sum(axis=(1, 2))
    before = np.abs(old.astype(np.int16) - gt).sum(axis=3)
    after = np.abs(new.astype(np.int16) - gt).sum(axis=3)
    before = (before * mask).sum(axis=(1,2))
    after = (after * mask).sum(axis=(1,2))
    n = int(count.sum())
    if n == 0 or before.sum() == 0:
        raise ValueError("Insufficient evaluation pixels")
    original_mae = float(before.sum() / (3 * n))
    proposal_mae = float(after.sum() / (3 * n))
    coverage = float(changed.sum() / n)
    bad = int(np.count_nonzero(after - before > 3 * count))
    eligible = int(np.count_nonzero(count))
    passed = (proposal_mae <= 0.9 * original_mae and coverage >= 0.25
              and outside == 0 and bad <= 0.1 * eligible)
    summary = dict(
        name=name, git_blob=str(cache["digest"]), ffmpeg=str(cache["version"]),
        frames=len(count), eligible=eligible, mask_px=n, reused_px=int(changed.sum()),
        coverage=round(coverage,5), outside_channel_changes=outside,
        original_mae_255=round(original_mae,5), prototype_mae_255=round(proposal_mae,5),
        relative_drop_pct=round(100*(1-proposal_mae/original_mae),3),
        worse_by_over_one=bad, improved=int(np.count_nonzero(after < before)),
        unchanged=int(np.count_nonzero(after == before)), passed=bool(passed))
    rows = [dict(frame=t, mask_px=int(count[t]), reused_px=int(changed[t]),
                 raw_l1_current=int(before[t]), raw_l1_prototype=int(after[t]))
            for t in range(len(count))]
    return dict(summary=summary, per_frame=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--decode", type=Path, help="write a temporary compressed array to stdout")
    group.add_argument("--cache", type=Path, nargs=2, help="score the two decoded archives")
    group.add_argument("--examples", type=Path, help="decode + score directly from the two comparison MP4s")
    args = cli.parse_args()
    if args.decode:
        np.savez_compressed(sys.stdout.buffer, **decode(args.decode))
        sys.exit(0)
    if args.cache:
        results = []
        for path in args.cache:
            with np.load(path, allow_pickle=False) as cache:
                results.append(score(cache))
    else:
        results = [score(decode(args.examples / (name + "_compare.mp4"))) for name in CLIPS]
    if set(r["summary"]["name"] for r in results) != set(CLIPS):
        raise ValueError("Need both distinct clips")
    print(json.dumps(dict(
        warning="Two compressed montages; inferred masks. No OSOR run, not raw PROVE-M.",
        kept_for_raw_study=all(r["summary"]["passed"] for r in results),
        results=results
    ), indent=2))
