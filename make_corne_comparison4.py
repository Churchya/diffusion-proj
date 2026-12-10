#!/usr/bin/env python3
"""
Build 4-method CORNE-Val comparison (SDXL, ObjectClear, OSOR, OSOR + Alpha Comp)
with paired statistics and a crisp visual comparison grid for report/poster.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from statistics import fmean, median

import numpy as np
from PIL import Image, ImageDraw

import run as base_run
from osor_enhanced import ROOT


def bootstrap_ci(values, n_boot=2000, seed=42):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(fmean(rng.choices(values, k=n)) for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]]


def load_csv_map(path: Path):
    out = {}
    with path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            out[(r["mask"], r["sample"])] = r
    return out


def label_tile(img: Image.Image, text: str) -> Image.Image:
    im = img.copy()
    draw = ImageDraw.Draw(im)
    w = max(90, len(text) * 8 + 16)
    draw.rectangle([4, 4, 4 + w, 26], fill=(0, 0, 0))
    draw.text((10, 8), text, fill=(255, 255, 255))
    return im


def main():
    three_csv = ROOT / "runs" / "objectclear-20261210-174446" / "full" / "three-methods.csv"
    alpha_dir = ROOT / "runs" / "osor-alpha-full"
    alpha_csv = alpha_dir / "per-image.csv"
    comp3_json = ROOT / "runs" / "objectclear-20261210-174446" / "full" / "comparison3.json"

    comp3 = json.loads(comp3_json.read_text())
    alpha_map = load_csv_map(alpha_csv)

    # Load three-methods rows
    three_rows = {}
    with three_csv.open("r", newline="") as f:
        for r in csv.DictReader(f):
            three_rows[(r["mask"], r["sample"])] = r

    result = {"images_per_method": 654, "mask_conditions": {}}
    metrics = ("psnr_full", "psnr_object", "psnr_effect_only", "outside_mae")

    for mask in ("object", "effect", "eroded"):
        common = sorted(s for (m, s) in alpha_map if m == mask and (m, s) in three_rows)
        c3 = comp3["mask_conditions"][mask]
        entry = {
            "images_per_method": len(common),
            "median_seconds": {
                **c3["median_seconds"],
                "osor_alpha": median(float(alpha_map[(mask, s)]["seconds"]) for s in common),
            },
        }
        for mk in metrics:
            a_vals = [float(alpha_map[(mask, s)][mk]) for s in common]
            oc_col = f"objectclear_{mk}"
            osor_col = f"osor_{mk}"
            # Check column naming in three-methods.csv
            sample0 = three_rows[(mask, common[0])]
            if oc_col not in sample0:
                oc_vals = None
                osor_vals = None
            else:
                oc_vals = [float(three_rows[(mask, s)][oc_col]) for s in common]
                osor_vals = [float(three_rows[(mask, s)][osor_col]) for s in common]

            m_entry = {
                "sdxl": c3[mk]["sdxl"],
                "objectclear": c3[mk]["objectclear"],
                "osor": c3[mk]["osor"],
                "osor_alpha": fmean(a_vals),
            }
            if osor_vals is not None:
                d_osor = [a - b for a, b in zip(a_vals, osor_vals)]
                d_oc = [a - b for a, b in zip(a_vals, oc_vals)]
                higher_better = mk != "outside_mae"
                m_entry["osor_alpha_minus_osor"] = {
                    "mean": fmean(d_osor),
                    "ci95": bootstrap_ci(d_osor),
                    "better_fraction": fmean([1.0 if (d > 0 if higher_better else d < 0) else 0.0 for d in d_osor]),
                }
                m_entry["osor_alpha_minus_objectclear"] = {
                    "mean": fmean(d_oc),
                    "ci95": bootstrap_ci(d_oc),
                    "better_fraction": fmean([1.0 if (d > 0 if higher_better else d < 0) else 0.0 for d in d_oc]),
                }
            entry[mk] = m_entry
        result["mask_conditions"][mask] = entry

    (alpha_dir / "comparison4.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("Saved comparison4.json")

    # Build a 4-row visual comparison grid (Input+Mask | SDXL | ObjectClear | OSOR | OSOR+Alpha | GT)
    manifest = base_run.load_manifest()
    # Pick 4 diverse object-mask samples that have alpha_vis saved and high psnr_full improvement
    alpha_vis_dir = alpha_dir / "alpha_vis"
    candidates = sorted(p.stem for p in alpha_vis_dir.glob("*.png"))[:12]
    # Rank by psnr_full gain over baseline if available, else pick first 4
    chosen = candidates[:4]

    osor_base_dir = ROOT / "runs" / "full-20261209-225331" / "osor" / "object"
    sdxl_a_dir = ROOT / "runs" / "full-20261209-225331" / "sdxl-a" / "object"
    sdxl_b_dir = ROOT / "runs" / "full-20261209-225331" / "sdxl-b" / "object"
    oc_dirs = list((ROOT / "runs" / "objectclear-20261210-174446").rglob("object"))

    tw, th = 320, 240
    rows_imgs = []
    for name in chosen:
        if name not in manifest:
            continue
        source, target, obj, eff = base_run.load_sample(manifest[name], 512)
        # Red overlay on object mask
        src_np = np.asarray(source, dtype=np.float32)
        m_bool = np.asarray(obj) > 127
        src_np[m_bool, 0] = np.clip(src_np[m_bool, 0] * 0.55 + 115, 0, 255)
        src_np[m_bool, 1] *= 0.55
        src_np[m_bool, 2] *= 0.55
        inp_vis = Image.fromarray(src_np.astype(np.uint8))

        sdxl_p = (sdxl_a_dir / f"{name}.png") if (sdxl_a_dir / f"{name}.png").is_file() else (sdxl_b_dir / f"{name}.png")
        osor_p = osor_base_dir / f"{name}.png"
        alpha_out_p = alpha_dir / "object" / f"{name}.png"
        oc_p = None
        for od in oc_dirs:
            cand = od / f"{name}.png"
            if cand.is_file():
                oc_p = cand
                break
        if not (sdxl_p.is_file() and osor_p.is_file() and alpha_out_p.is_file() and oc_p is not None):
            continue

        tiles = [
            label_tile(inp_vis.resize((tw, th), Image.Resampling.BICUBIC), "Input + Mask"),
            label_tile(Image.open(sdxl_p).convert("RGB").resize((tw, th), Image.Resampling.BICUBIC), "SDXL (25-step)"),
            label_tile(Image.open(oc_p).convert("RGB").resize((tw, th), Image.Resampling.BICUBIC), "ObjectClear (20-step)"),
            label_tile(Image.open(osor_p).convert("RGB").resize((tw, th), Image.Resampling.BICUBIC), "OSOR (Vanilla)"),
            label_tile(Image.open(alpha_out_p).convert("RGB").resize((tw, th), Image.Resampling.BICUBIC), "OSOR + Alpha (Ours)"),
            label_tile(target.resize((tw, th), Image.Resampling.BICUBIC), "Clean GT"),
        ]
        row_img = Image.new("RGB", (tw * len(tiles), th))
        for i, t_im in enumerate(tiles):
            row_img.paste(t_im, (i * tw, 0))
        rows_imgs.append(row_img)

    if rows_imgs:
        grid = Image.new("RGB", (rows_imgs[0].width, th * len(rows_imgs)))
        for i, r_im in enumerate(rows_imgs):
            grid.paste(r_im, (0, i * th))
        grid.save(alpha_dir / "comparison4.jpg", quality=92)
        print(f"Saved comparison4.jpg with {len(rows_imgs)} rows")


if __name__ == "__main__":
    main()
