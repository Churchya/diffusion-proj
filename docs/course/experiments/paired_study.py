"""Paired audit on the complete, prespecified 2 + 9 montage split.

RGB MAE is measured on the *estimated* foreground. Same-pixel temporal
residual change is not optical flow, video flicker or official PROVE-M.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from aligned_background import recover_aligned_background
from archived_clips import DEV, TEST, decode
from check_visible_background import _red
from visible_background import recover_visible_background


METHODS = ("B", "V1", "V2")


def measure(pred, ref, mask, used, old, ids):
    residual = pred.astype(np.int16) - ref
    l1 = np.abs(residual).sum(axis=3, dtype=np.int32)
    spatial = np.sum(l1 * mask, axis=(1, 2), dtype=np.int64)
    n = mask.sum(axis=(1, 2))
    # Do not treat jumps over a removed frame as adjacent times.
    overlap = mask[1:] & mask[:-1] & (np.diff(ids) == 1)[:, None, None]
    delta = np.abs(np.diff(residual, axis=0)).sum(axis=3, dtype=np.int32)
    temporal = (delta * overlap).sum(axis=(1, 2), dtype=np.int64)
    outside = np.count_nonzero((pred != old) & (~mask)[..., None])
    return dict(
        mae=float(spatial.sum() / (3*n.sum())) if n.sum() else None,
        temporal=float(temporal.sum() / (3*overlap.sum())) if overlap.sum() else None,
        coverage=float(used.sum() / n.sum()) if n.sum() else None,
        outside_channels=int(outside),
    ), dict(l1=spatial, reused=used.sum(axis=(1, 2)),
            temporal_l1=np.r_[0, temporal], overlap=np.r_[0, overlap.sum(axis=(1, 2))])


def compare(data, label):
    src, old, ids = data["overlay"], data["baseline"], data["frames"]
    mask = _red(src) if "mask" not in data else data["mask"]
    count = mask.sum(axis=(1, 2))
    predictions = {"B": (old, np.zeros_like(mask))}
    for k, fn in (("V1", recover_visible_background), ("V2", recover_aligned_background)):
        predictions[k] = fn(src, mask, old)
    # No method receives the clean reference. No rankings until prediction is over.
    ref = data["reference"]
    stats, traces = {}, {}
    for k, (pred, used) in predictions.items():
        stats[k], traces[k] = measure(pred, ref, mask, used, old, ids)
        diff = traces[k]["l1"] - traces["B"]["l1"]
        stats[k].update(
            better=int(np.count_nonzero(diff < 0)),
            tied=int(np.count_nonzero((diff == 0) & (count > 0))),
            worse=int(np.count_nonzero(diff > 0)),
            worse_over_one=int(np.count_nonzero(diff > 3 * count)),
        )
    rows = []
    for j, t in enumerate(ids):
        row = dict(clip=label, frame=int(t), mask_pixels=int(count[j]),
                   adjacent_overlap=int(traces["B"]["overlap"][j]))
        for k in METHODS:
            for name in ("l1", "temporal_l1", "reused"):
                row[k+"_"+name] = int(traces[k][name][j])
        rows.append(row)
    metadata = dict(clip=label, frames=len(ids), scored=int(np.count_nonzero(count)),
                    mask_pixels=int(count.sum()), overlap_pixels=sum(r["adjacent_overlap"] for r in rows))
    metadata.update(stats)
    return metadata, rows, predictions


def aggregate(records):
    if any(not r["scored"] or not r["overlap_pixels"] for r in records):
        return dict(passed=False, reason="Undefined scores; see individual rows")
    overall = {}
    for k in METHODS:
        overall[k] = {key: float(np.mean([r[k][key] for r in records]))
                      for key in ("mae", "temporal", "coverage")}
        for key in ("outside_channels", "better", "tied", "worse", "worse_over_one"):
            overall[k][key] = sum(r[k][key] for r in records)
    b, v1, v2 = (overall[k] for k in METHODS)
    tests = dict(
        mae_at_least_5pct_better_than_B=v2["mae"] <= .95*b["mae"],
        mae_better_than_V1=v2["mae"] < v1["mae"],
        clips_improved_1pct_vs_B=sum(r["V2"]["mae"] <= .99*r["B"]["mae"] for r in records) >= 5,
        temporal_not_worse_than_B_or_V1=v2["temporal"] <= min(b["temporal"], v1["temporal"]),
        no_clip_regresses_over_5pct=all(r["V2"]["mae"] <= 1.05*r["B"]["mae"] for r in records),
        per_clip_over_one_at_most_10pct=all(r["V2"]["worse_over_one"] <= .1*r["scored"] for r in records),
        unchanged_outside=v2["outside_channels"] == 0,
    )
    failures = [r["clip"] for r in records if (r["V2"]["mae"] > 1.05*r["B"]["mae"]
                or r["V2"]["worse_over_one"] > .1*r["scored"])]
    return dict(means=overall, checks=tests, local_failures=failures, passed=all(tests.values()))


def evaluate(base, out, split):
    out.mkdir(exist_ok=True, parents=True)
    selected = TEST if split == "heldout" else DEV
    records, rows = [], []
    for cid in selected:
        label = f"M_{cid:04d}"
        data = decode(base, cid)
        stats, details, _ = compare(data, label)
        stats.update(panel_hw_after_trim=list(data["overlay"].shape[1:3]),
                     blob=data["blob"], yuv_sha256=data["yuv_sha256"])
        records.append(stats)
        rows.extend(details)
        print(label, *(f"{k} {stats[k]['mae']:.4f}" if stats[k]['mae'] is not None
                       else f"{k} n/a" for k in METHODS), flush=True)
        del data, _
    files = ("visible_background.py", "aligned_background.py", "archived_clips.py",
             "check_visible_background.py", "paired_study.py", "STAGE2_PROTOCOL.md", "decode_yuv.mjs")
    doc = dict(
        scope="Compressed proxy only. Estimated masks; no new model inference. MAE lower is better.",
        split=split, records=records, total_frames=len(rows),
        code_sha256={f: sha256(Path(__file__).with_name(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                     for f in files},
    )
    if split == "heldout":
        doc["evaluation"] = aggregate(records)
        print(json.dumps(doc["evaluation"], indent=2))
    with (out / f"{split}.csv").open("w", newline="", encoding="utf8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / f"{split}.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n",
                                       encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("examples/prove_m"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "heldout"), required=True)
    args = parser.parse_args()
    evaluate(args.examples, args.out, args.split)
