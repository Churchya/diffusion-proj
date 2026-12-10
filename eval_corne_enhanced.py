#!/usr/bin/env python3
"""
Evaluate Modification 1 (Deterministic VAE + Alpha-Guided Pixel Compositing)
on CORNE-Val using the exact protocol of run.py, and compare against the
existing SDXL / ObjectClear / OSOR baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms.functional import to_tensor

import run as base_run
from osor_enhanced import CompositingConfig, EnhancedOSOR, ROOT, build_pixel_alpha


def eval_corne(args):
    manifest = base_run.load_manifest()
    samples = list(manifest)
    random.Random(args.seed).shuffle(samples)
    samples = samples[args.offset:]
    samples = samples[:args.limit] if args.limit else samples

    engine = EnhancedOSOR(device=args.device)
    device = torch.device(args.device)

    if args.sweep:
        # Quick calibration on a small subset to inspect alpha stats and 4 clean settings
        configs = {
            "vanilla_det": CompositingConfig(enabled=False, deterministic_vae=True),
            "raw_alpha": CompositingConfig(enabled=True, deterministic_vae=True, low_thresh=0.0, high_thresh=1.0, dilate_px=0, blur_px=0, union_input_mask=False),
            "soft_005_045": CompositingConfig(enabled=True, deterministic_vae=True, low_thresh=0.05, high_thresh=0.45, dilate_px=4, blur_px=7, union_input_mask=True),
            "soft_005_030": CompositingConfig(enabled=True, deterministic_vae=True, low_thresh=0.05, high_thresh=0.30, dilate_px=6, blur_px=7, union_input_mask=True),
            "soft_008_035": CompositingConfig(enabled=True, deterministic_vae=True, low_thresh=0.08, high_thresh=0.35, dilate_px=6, blur_px=9, union_input_mask=True),
        }
        stats = {k: defaultdict(list) for k in configs}
        alpha_bg_vals, alpha_eff_vals = [], []
        with torch.inference_mode():
            for idx, name in enumerate(samples):
                source, target, obj, eff = base_run.load_sample(manifest[name], args.resolution)
                mask = obj
                seed = args.seed + args.offset + idx
                lq = to_tensor(source).unsqueeze(0).to(device)
                m = to_tensor(mask).unsqueeze(0).to(device)
                raw = engine.predict_raw(lq, m, deterministic_vae=True, seed=seed)
                h, w = lq.shape[-2:]
                a_up = torch.nn.functional.interpolate(raw["alpha_latent"], size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                eff_np = (np.asarray(eff) > 0) | (np.asarray(obj) > 0)
                if (~eff_np).any():
                    alpha_bg_vals.append(float(np.percentile(a_up[~eff_np], 90)))
                if eff_np.any():
                    alpha_eff_vals.append(float(np.median(a_up[eff_np])))

                for cname, cfg in configs.items():
                    if cfg.enabled:
                        apx = build_pixel_alpha(
                            raw["alpha_latent"], m, h, w,
                            low_thresh=cfg.low_thresh, high_thresh=cfg.high_thresh,
                            dilate_px=cfg.dilate_px, blur_px=cfg.blur_px,
                            union_input_mask=cfg.union_input_mask,
                        )
                        x_out = (apx * raw["x_dec"] + (1.0 - apx) * lq).clamp(0.0, 1.0)
                    else:
                        x_out = raw["x_dec"]
                    out_img = Image.fromarray((x_out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8))
                    sc = base_run.scores(out_img, source, target, obj, eff, mask)
                    for mk in ("psnr_full", "psnr_object", "psnr_effect_only", "outside_mae"):
                        if sc[mk] is not None:
                            stats[cname][mk].append(sc[mk])

        print(f"Alpha stats (n={len(samples)}): bg p90 mean={fmean(alpha_bg_vals):.4f}, eff median mean={fmean(alpha_eff_vals):.4f}")
        for cname, d in stats.items():
            print(
                f"  {cname:14s} | full={fmean(d['psnr_full']):6.2f} "
                f"| obj={fmean(d['psnr_object']):6.2f} "
                f"| eff={fmean(d['psnr_effect_only']):6.2f} "
                f"| out_mae={fmean(d['outside_mae']):.5f}"
            )
        return

    comp = CompositingConfig(
        enabled=True,
        deterministic_vae=True,
        low_thresh=args.low_thresh,
        high_thresh=args.high_thresh,
        dilate_px=args.dilate_px,
        blur_px=args.blur_px,
        union_input_mask=args.union_mask,
    )
    output = args.output or ROOT / "runs" / datetime.now().strftime("osor-alpha-%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args) | {"output": str(output)}, ensure_ascii=False, indent=2) + "\n")

    rows = []
    skips = defaultdict(int)
    warmed_up = False
    with torch.inference_mode():
        for index, name in enumerate(samples):
            source, target, obj, eff = base_run.load_sample(manifest[name], args.resolution)
            kinds = {
                "object": obj,
                "effect": eff,
                "eroded": obj.filter(ImageFilter.MinFilter(2 * args.erosion + 1)),
            }
            for group in dict.fromkeys(args.masks):
                mask = kinds[group]
                if mask.getbbox() is None:
                    skips[group] += 1
                    continue
                seed = args.seed + args.offset + index
                if not warmed_up:
                    engine.remove_image(source, mask, seed=seed, comp=comp)
                    torch.cuda.synchronize(device)
                    warmed_up = True
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                result, alpha_vis = engine.remove_image(source, mask, seed=seed, comp=comp)
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - start
                peak_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

                image_file = (output / group / name).with_suffix(".png")
                image_file.parent.mkdir(parents=True, exist_ok=True)
                result.save(image_file)
                if args.save_alpha and group == "object" and index < 20:
                    alpha_file = (output / "alpha_vis" / name).with_suffix(".png")
                    alpha_file.parent.mkdir(parents=True, exist_ok=True)
                    alpha_vis.save(alpha_file)

                row = {
                    "sample": name,
                    "mask": group,
                    "seconds": seconds,
                    "peak_mib": peak_mib,
                    **base_run.scores(result, source, target, obj, eff, mask),
                }
                rows.append(row)
            if (index + 1) % 25 == 0 or index + 1 == len(samples):
                print(f"[{index + 1}/{len(samples)}] {name}", flush=True)

    with (output / "per-image.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for group in dict.fromkeys(args.masks):
        grows = [r for r in rows if r["mask"] == group]
        rep = {"images": len(grows), "empty_masks_skipped": skips[group]}
        for k in ("psnr_full", "psnr_object", "psnr_effect_only", "psnr_effect_outside_input", "outside_mae"):
            vals = [r[k] for r in grows if r.get(k) is not None]
            rep[k] = {"mean": fmean(vals) if vals else None, "count": len(vals)}
        rep["median_seconds"] = median([r["seconds"] for r in grows]) if grows else None
        rep["peak_mib"] = max((r["peak_mib"] for r in grows), default=None)
        summary[group] = rep

    report_str = json.dumps(summary, ensure_ascii=False, indent=2)
    (output / "summary.json").write_text(report_str + "\n")
    print(report_str)
    print(f"结果目录：{output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--erosion", type=int, default=4)
    parser.add_argument("--masks", nargs="+", default=list(base_run.MASK_GROUPS))
    parser.add_argument("--low-thresh", type=float, default=0.0)
    parser.add_argument("--high-thresh", type=float, default=1.0)
    parser.add_argument("--dilate-px", type=int, default=0)
    parser.add_argument("--blur-px", type=int, default=0)
    parser.add_argument("--union-mask", action="store_true")
    parser.add_argument("--save-alpha", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    eval_corne(args)


if __name__ == "__main__":
    main()
