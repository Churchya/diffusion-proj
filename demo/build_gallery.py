"""Rebuild or verify the offline five-column replay gallery.

Use with four --save outputs of the evaluation harness (dev/archive for each
method). Run with --check for an asset-only check; no model weights needed.

The archive review has nine clips with 76 timestamps each. M_0008 and M_0017
are development examples and have 81. Numbers are means of absolute RGB
differences in 0–255, with the denominator stated for every field. Reference
frames are never supplied to a candidate or to the window selection function.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from replay_windows import select_windows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "docs" / "course" / "experiments"))
from archived_clips import CLIPS, DEV, decode  # noqa: E402
from check_visible_background import _red  # noqa: E402

COLS = ("input", "B", "prior", "candidate", "reference")
LEN = 16
CROP = 128
SLOT = 7
DEFAULT = HERE / "site" / "img"


def sha(a):
    return sha256(a.tobytes()).hexdigest()


def masked_error(pixels, reference, mask):
    """All 3 channels, pooled within a clip, including unchanged pixels."""
    return float(np.abs(pixels[mask].astype(np.int16) - reference[mask]).mean())


def load(run, cid, raw, mask):
    """Bind predictions to the actual scored array and retained times."""
    name = f"M_{cid:04d}"
    desc = json.loads((run / "result.json").read_text(encoding="utf-8"))
    row = next(r for r in desc["records"] if r["clip"] == name)
    if row["blob"] != raw["blob"] or row["yuv_sha256"] != raw["yuv_sha256"]:
        raise ValueError(f"{name}: source mismatch")
    with np.load(run / f"{name}.npz", allow_pickle=False) as bundle:
        arr = bundle["pred"]
        np.testing.assert_array_equal(bundle["frames"], raw["frames"])
    b = raw["baseline"]
    if arr.dtype != np.uint8 or arr.shape != b.shape or sha(arr) != row["prediction_sha256"]:
        raise ValueError(f"{name}: unverified array")
    if np.any(np.any(arr != b, axis=3) & ~mask):
        raise ValueError(f"{name}: edited outside the estimated mask")
    if "X" in row and "B" in row:
        for pixels, label in ((arr, "X"), (b, "B")):
            score = masked_error(pixels, raw["reference"], mask)
            if score != row[label]["mae"]:
                raise ValueError(f"{name}: gallery does not match scored {label} pixels")
    return arr, desc["sha256"]


def window(panels, mask, ids, clip, kind, first, x, y, side, supported=True):
    """Raw crop, plus whole-window and whole-frame denominators kept separate."""
    start = int(np.searchsorted(ids, first))
    span = slice(start, start + LEN)
    np.testing.assert_array_equal(ids[span], np.arange(first, first + LEN))
    box = (span, slice(y, y + side), slice(x, x + side))
    crops = [a[box] for a in panels]
    if any(a.shape != (LEN, side, side, 3) for a in crops):
        raise ValueError("Bad crop geometry")
    area = mask[box]
    record = dict(clip=f"M_{clip:04d}", kind=kind, first=first, last=first+LEN-1,
                  shown=first+SLOT, xywh=[x, y, side, side], supported=supported,
                  mask_pixels=int(area.sum()), crop_pixels=int(area.size), methods={})
    middle = start + SLOT
    gt = panels[-1][middle].astype(np.int16)
    for n, key in enumerate(COLS[1:4], 1):
        residual = np.abs(crops[n].astype(np.int16) - crops[-1])
        frame_diff = np.abs(panels[n][middle].astype(np.int16) - gt)
        record["methods"][key] = {
            "whole_crop_mae": float(residual.mean()),
            "mask_in_crop_mae": float(residual[area].mean()) if area.any() else None,
            "middle_frame_mask_mae": float(frame_diff[mask[middle]].mean()) if mask[middle].any() else None,
        }
    record["middle_frame_mask_pixels"] = int(mask[middle].sum())
    record["delta"] = (record["methods"]["candidate"]["whole_crop_mae"]
                       - record["methods"]["B"]["whole_crop_mae"])
    return record, crops


def verify_pixels(record, arrays):
    """Cross-check the three labeled metrics recoverable directly from each PNG."""
    mask = _red(arrays[0])
    if int(mask.sum()) != record["mask_pixels"]:
        raise ValueError("Crop mask mismatch")
    for key, crop in zip(COLS[1:4], arrays[1:4]):
        residual = abs(crop.astype(np.int16) - arrays[-1])
        row = record["methods"][key]
        if float(residual.mean()) != row["whole_crop_mae"]:
            raise ValueError("Whole-crop metric mismatch")
        if mask.any() and float(residual[mask].mean()) != row["mask_in_crop_mae"]:
            raise ValueError("Masked metric mismatch")
        if np.any(np.any(crop != arrays[1], axis=3) & ~mask):
            raise ValueError("Changed pixels outside mask")


def summary(clips):
    """Clip-balanced scores, separate from the illustrative local details."""
    archive = [r for r in clips.values() if not r["development"]]
    means = {key: sum(r["mae"][key] for r in archive) / len(archive) for key in COLS[1:4]}
    return dict(clips=len(archive), frames=sum(r["frame_count"] for r in archive),
                scored=sum(r["scored"] for r in archive), mae=means,
                gain=1 - means["candidate"] / means["B"],
                improved_1pct=sum(r["mae"]["candidate"] <= .99 * r["mae"]["B"] for r in archive))


def check(output):
    data = json.loads((output / "recovery.json").read_text(encoding="utf-8"))
    if len(data["clips"]) != 11 or len(data["windows"]) != 33:
        raise ValueError("Incomplete window manifest")
    if data["columns"] != list(COLS) or set(data["gallery"]) != {"lamp", "gain", "weak", "seat"}:
        raise ValueError("Unexpected gallery layout")
    for cid, blob in CLIPS.items():
        r = data["clips"][f"M_{cid:04d}"]
        if (r["blob"], r["development"], r["frame_count"]) != (blob, cid in DEV, 81 if cid in DEV else 76):
            raise ValueError("Unexpected clip population")
    metrics = summary(data["clips"])
    if (metrics["clips"], metrics["frames"], metrics["scored"]) != (9, 684, 661) or data["archive"] != metrics:
        raise ValueError("Inconsistent full-frame summary")
    print("9 replay clips, full-frame estimated mask:", metrics["mae"])
    ranked = [w for w in data["windows"] if w["kind"] != "background"
              and not data["clips"][w["clip"]]["development"] and w["supported"]]
    if len(ranked) != 18 or data["gallery"]["gain"] != min(ranked, key=lambda w: w["delta"]):
        raise ValueError("Positive example inconsistent with fixed window ranking")
    if data["gallery"]["weak"] != max(ranked, key=lambda w: w["delta"]):
        raise ValueError("Negative example inconsistent with fixed window ranking")
    for label, item in data["gallery"].items():
        if (item["last"] - item["first"] + 1 != LEN or item["shown"] != item["first"] + SLOT
                or item["xywh"][2:] != [CROP, CROP] or item["crop_pixels"] != LEN*CROP*CROP):
            raise ValueError("Unexpected frame or crop")
        with Image.open(output / f"recovery-{label}.png") as image:
            if image.mode != "RGB" or image.size != (len(COLS)*CROP, LEN*CROP):
                raise ValueError("Bad PNG dimensions")
            pixels = np.asarray(image)
        if sha(pixels) != data["sheet_rgb_sha256"][label]:
            raise ValueError("RGB fingerprint mismatch")
        panels = [a.squeeze(2) for a in np.split(pixels.reshape(LEN, CROP, 5, CROP, 3), 5, axis=2)]
        verify_pixels(item, panels)
        print(label, item["clip"], item["first"], item["last"], "delta", round(item["delta"], 4))


def build(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    records = []
    panels_by_slot = {}
    slots = {}
    results = dict(columns=COLS, note="mask_in_crop_mae: pooled estimated mask within 16 frames; "
                   "whole_crop_mae: all pixels in the window; middle_frame_mask_mae: full-frame "
                   "estimated mask on shown frame, not limited to crop. RGB 0-255. Frame ids start at 0.",
                   criteria="2x9 fixed 16-frame input-only windows, post-hoc extremes of whole_crop_mae delta. "
                   "2 development clips and unmasked controls excluded from ranking.",
                   clips={}, windows=records, gallery=slots, sheet_rgb_sha256={})
    for cid in CLIPS:
        split = "dev" if cid in DEV else "archive"
        raw = decode(ROOT / "examples" / "prove_m", cid)
        ids, src = raw["frames"], raw["overlay"]
        mask = _red(src)
        locations = select_windows(src, ids, mask)
        prior, h0 = load(getattr(args, "prior_" + split), cid, raw, mask)
        candidate, h1 = load(getattr(args, split), cid, raw, mask)
        hashes = {"prior": h0, "candidate": h1}
        if results.setdefault("code_sha256", hashes) != hashes:
            raise ValueError("Mixed method versions")
        panels = (src, raw["baseline"], prior, candidate, raw["reference"])
        results["clips"][f"M_{cid:04d}"] = dict(
            development=cid in DEV, blob=raw["blob"], yuv_sha256=raw["yuv_sha256"],
            frame_count=len(ids), mask_pixels=int(mask.sum()), mask_sha256=sha(mask),
            scored=int(mask.any(axis=(1, 2)).sum()),
            mae={k: masked_error(p, panels[-1], mask) for k, p in zip(COLS[1:4], panels[1:4])},
            prior_sha256=sha(prior), candidate_sha256=sha(candidate))
        for kind, coordinates in locations.items():
            row, crops = window(panels, mask, ids, cid, kind, **coordinates)
            records.append(row)
            if cid in DEV or kind == "background" or not row["supported"]:
                continue
            for slot in ("gain", "weak"):
                sign = -1 if slot == "gain" else 1
                if slot not in slots or sign*row["delta"] > sign*slots[slot]["delta"]:
                    slots[slot] = row
                    panels_by_slot[slot] = [p.copy() for p in crops]
            if cid == 6 and kind == "motion":
                slots["seat"] = row
                panels_by_slot["seat"] = [p.copy() for p in crops]
        if cid == 8:
            # Central 128 px square of the established development crop (168,35,144,175).
            row, crops = window(panels, mask, ids, cid, "development", 53, 176, 58, 128)
            slots["lamp"] = row
            panels_by_slot["lamp"] = [p.copy() for p in crops]
        print("Verified", cid, flush=True)
    results["archive"] = summary(results["clips"])
    for slot, arrays in panels_by_slot.items():
        pixels = np.concatenate(arrays, axis=2).reshape(LEN*CROP, len(COLS)*CROP, 3)
        Image.fromarray(pixels).save(output / f"recovery-{slot}.png")
        results["sheet_rgb_sha256"][slot] = sha(pixels)
    (output / "recovery.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    check(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ["dev", "archive", "prior-dev", "prior-archive"]:
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="Verify packaged RGB and window metrics; do not rerun models")
    opts = parser.parse_args()
    if opts.check:
        check(opts.output)
    elif all([opts.dev, opts.archive, opts.prior_dev, opts.prior_archive]):
        build(opts)
    else:
        parser.error("Pass --check or all four run directories")
