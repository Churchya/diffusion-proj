#!/usr/bin/env python3
"""
Lightweight CLI & Python helper for the frontend demo.

Examples:
  # Single image removal (with Alpha-Guided Pixel Compositing)
  .conda/bin/python demo_cli.py image --input in.png --mask mask.png --output out.png --alpha-out alpha.png

  # Video removal (with Video-OSOR: Det. VAE + Warped Noise + Temporal Alpha + Alpha-Scoped Flow Fusion)
  .conda/bin/python demo_cli.py video --input in.mp4 --mask mask.mp4 --output out.mp4 --mode ours
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image

from osor_enhanced import CompositingConfig, EnhancedOSOR
from video_osor import VideoOSORPipeline


def resize_multiple_16(img: Image.Image, short_side: int = 512, nearest: bool = False) -> Image.Image:
    scale = min(1.0, short_side / min(img.size))
    size = tuple(max(16, math.ceil(length * scale / 16) * 16) for length in img.size)
    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC
    return img.resize(size, resample)


def main():
    parser = argparse.ArgumentParser(description="OSOR-Video Demo CLI")
    sub = parser.add_subparsers(dest="task", required=True)

    p_img = sub.add_parser("image", help="Remove object & shadow/reflection from a single image")
    p_img.add_argument("--input", type=Path, required=True)
    p_img.add_argument("--mask", type=Path, required=True)
    p_img.add_argument("--output", type=Path, required=True)
    p_img.add_argument("--alpha-out", type=Path)
    p_img.add_argument("--resolution", type=int, default=512)
    p_img.add_argument("--vanilla", action="store_true", help="Disable Alpha-Guided Pixel Compositing")
    p_img.add_argument("--seed", type=int, default=42)
    p_img.add_argument("--device", default="cuda:0")

    p_vid = sub.add_parser("video", help="Remove object & shadow/reflection from a short video")
    p_vid.add_argument("--input", type=Path, required=True)
    p_vid.add_argument("--mask", type=Path, required=True)
    p_vid.add_argument("--output", type=Path, required=True)
    p_vid.add_argument("--mode", choices=("vanilla", "pixel_flow", "mod1_alpha", "ours"), default="ours")
    p_vid.add_argument("--visible-refine", action="store_true",
                       help="Experimental: correct masked residuals only where past and future visible RGB agree (--mode ours)")
    p_vid.add_argument("--resolution", type=int, default=512)
    p_vid.add_argument("--seed", type=int, default=42)
    p_vid.add_argument("--device", default="cuda:0")

    args = parser.parse_args()

    if args.task == "image":
        src = Image.open(args.input).convert("RGB")
        orig_size = src.size
        msk = Image.open(args.mask).convert("L").resize(orig_size, Image.Resampling.NEAREST)
        src_r = resize_multiple_16(src, args.resolution, nearest=False)
        msk_r = resize_multiple_16(msk, args.resolution, nearest=True).point(lambda v: 255 if v >= 128 else 0)

        engine = EnhancedOSOR(device=args.device)
        comp = CompositingConfig(enabled=(not args.vanilla), deterministic_vae=(not args.vanilla))
        out, alpha = engine.remove_image(src_r, msk_r, seed=args.seed, comp=comp)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.resize(orig_size, Image.Resampling.BICUBIC).save(args.output)
        if args.alpha_out:
            args.alpha_out.parent.mkdir(parents=True, exist_ok=True)
            alpha.resize(orig_size, Image.Resampling.BICUBIC).save(args.alpha_out)
        print(json.dumps({"status": "ok", "output": str(args.output), "size": list(orig_size)}))
    else:
        if args.visible_refine and args.mode != "ours":
            parser.error("--visible-refine requires --mode ours")
        pipe = VideoOSORPipeline(device=args.device, load_flow=(args.mode in ("pixel_flow", "ours")))
        info = pipe.remove_video_file(
            video_path=args.input,
            mask_path=args.mask,
            output_path=args.output,
            mode=args.mode,
            short_side=args.resolution,
            seed=args.seed,
            visible_refine=args.visible_refine,
        )
        print(json.dumps({"status": "ok", "output": str(args.output), **info}, ensure_ascii=False))


if __name__ == "__main__":
    main()
