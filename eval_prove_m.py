#!/usr/bin/env python3
"""
Benchmark video object & effect removal methods on PROVE-M.

Supports multi-GPU sharding (--shard 0/2, --shard 1/2) and merging (--merge).
Computes spatial metrics against paired clean GT videos and unbiased temporal
warping metrics using optical flow estimated on the clean GT video.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from osor_enhanced import ROOT, dilate_mask
from video_osor import (
    VideoOSORConfig,
    VideoOSORPipeline,
    read_mask_video,
    read_video_rgb,
    warp_tensor,
    write_video_rgb,
)


PROVE_M_DIR = ROOT / "assets" / "prove-bench" / "PROVE-M"
DEFAULT_MODES = ("vanilla", "pixel_flow", "mod1_alpha", "ours")


def list_prove_m_ids(prove_dir: Path = PROVE_M_DIR) -> List[str]:
    vids = {p.stem for p in (prove_dir / "videos").glob("*.mp4")}
    masks = {p.stem for p in (prove_dir / "masks").glob("*.mp4")}
    gts = {p.stem for p in (prove_dir / "gts").glob("*.mp4")}
    common = sorted(vids & masks & gts)
    if not common:
        raise RuntimeError(f"No complete PROVE-M triplets found in {prove_dir}")
    return common


@torch.inference_mode()
def evaluate_sequence(
    pred_np: np.ndarray,
    orig_np: np.ndarray,
    gt_np: np.ndarray,
    masks_np: np.ndarray,
    gt_flows: Dict[str, List[Optional[torch.Tensor]]],
    lpips_model,
    device: torch.device,
) -> Dict[str, float]:
    t_len, h, w, _ = pred_np.shape
    pred_t = torch.from_numpy(pred_np).permute(0, 3, 1, 2).float() / 255.0
    orig_t = torch.from_numpy(orig_np).permute(0, 3, 1, 2).float() / 255.0
    gt_t = torch.from_numpy(gt_np).permute(0, 3, 1, 2).float() / 255.0
    mask_t = (torch.from_numpy(masks_np).unsqueeze(1).float() / 255.0) > 0.5

    # Dilated 24px halo around object mask to capture shadows/reflections
    edit_region = dilate_mask(mask_t.float(), radius=24) > 0.5
    halo_region = edit_region & (~mask_t)
    bg_region = ~edit_region

    sq_err = (pred_t - gt_t) ** 2  # (T, 3, H, W)
    abs_orig_diff = torch.abs(pred_t - orig_t)

    def region_psnr(region_mask: torch.Tensor) -> Optional[float]:
        # region_mask: (T, 1, H, W) bool
        m3 = region_mask.expand_as(sq_err)
        if not m3.any():
            return None
        mse = float(sq_err[m3].mean().item())
        return float(-10.0 * np.log10(max(mse, 1e-12)))

    psnr_full = float(-10.0 * np.log10(max(float(sq_err.mean().item()), 1e-12)))
    psnr_mask = region_psnr(mask_t)
    psnr_halo = region_psnr(halo_region)
    outside_mae = float(abs_orig_diff[bg_region.expand_as(abs_orig_diff)].mean().item()) if bg_region.any() else None

    # Full-frame LPIPS against GT (batched on GPU)
    lpips_vals = []
    batch = 16
    for s in range(0, t_len, batch):
        p_b = pred_t[s : s + batch].to(device) * 2.0 - 1.0
        g_b = gt_t[s : s + batch].to(device) * 2.0 - 1.0
        v = lpips_model(p_b, g_b).view(-1)
        lpips_vals.extend(v.cpu().tolist())
    lpips_full = float(fmean(lpips_vals))

    # Unbiased temporal consistency using GT optical flow
    warp_full_errs = []
    warp_edit_errs = []
    tlpips_vals = []

    for t in range(1, t_len):
        f_b = gt_flows["flow_b"][t].to(device)
        v_b = gt_flows["valid_b"][t].to(device)  # (1, 1, H, W)
        cur = pred_t[t : t + 1].to(device)
        prev = pred_t[t - 1 : t].to(device)
        warped_prev, in_b = warp_tensor(prev, f_b, mode="bilinear")
        valid = (v_b * in_b)  # (1, 1, H, W)
        diff = torch.abs(cur - warped_prev).mean(dim=1, keepdim=True)  # (1, 1, H, W)

        v_sum = float(valid.sum().item())
        if v_sum > 1.0:
            warp_full_errs.append(float((diff * valid).sum().item() / v_sum))

        ed = edit_region[t : t + 1].to(device).float() * valid
        e_sum = float(ed.sum().item())
        if e_sum > 1.0:
            warp_edit_errs.append(float((diff * ed).sum().item() / e_sum))

        # Perceptual temporal difference on every 2nd transition for speed
        if t % 2 == 1:
            # Mask out invalid border pixels to avoid border bias in tLPIPS
            m_cur = cur * valid
            m_wp = warped_prev * valid
            tv = float(lpips_model(m_cur * 2.0 - 1.0, m_wp * 2.0 - 1.0).item())
            tlpips_vals.append(tv)

    masked_mae = (
        float(np.abs(pred_np.astype(np.float32) - gt_np.astype(np.float32))[masks_np > 127].mean())
        if (masks_np > 127).any()
        else None
    )

    return {
        "psnr_full": psnr_full,
        "psnr_mask": psnr_mask,
        "psnr_halo": psnr_halo,
        "masked_mae": masked_mae,
        "outside_mae": outside_mae,
        "lpips_full": lpips_full,
        "warp_err_full": float(fmean(warp_full_errs)) if warp_full_errs else None,
        "warp_err_edit": float(fmean(warp_edit_errs)) if warp_edit_errs else None,
        "tlpips": float(fmean(tlpips_vals)) if tlpips_vals else None,
    }


def make_labeled_panel(frame_np: np.ndarray, label: str) -> np.ndarray:
    img = Image.fromarray(frame_np)
    draw = ImageDraw.Draw(img)
    pad_w = max(120, len(label) * 9 + 18)
    draw.rectangle([6, 6, 6 + pad_w, 30], fill=(0, 0, 0))
    draw.text((14, 11), label, fill=(255, 255, 255))
    return np.asarray(img)


def save_comparison_assets(
    vid_id: str,
    orig_np: np.ndarray,
    gt_np: np.ndarray,
    masks_np: np.ndarray,
    outputs: Dict[str, np.ndarray],
    out_dir: Path,
    fps: float,
) -> None:
    """Save 2x2 or 1x4 side-by-side MP4 and a 5-frame filmstrip PNG for report/poster."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Create masked input visualization (red tint on mask)
    masked_vis = orig_np.copy().astype(np.float32)
    m_bool = masks_np > 127
    masked_vis[m_bool, 0] = np.clip(masked_vis[m_bool, 0] * 0.55 + 115.0, 0, 255)
    masked_vis[m_bool, 1] *= 0.55
    masked_vis[m_bool, 2] *= 0.55
    masked_vis = masked_vis.astype(np.uint8)

    # Order for 2x3 grid if 4+ methods, else 2x2
    panels_spec = [("Input + Mask", masked_vis)]
    for mode, label in [
        ("vanilla", "OSOR (Frame-by-Frame)"),
        ("pixel_flow", "OSOR + Pixel Flow"),
        ("mod1_alpha", "OSOR + Alpha Comp"),
        ("ours", "Ours (Video-OSOR)"),
    ]:
        if mode in outputs:
            panels_spec.append((label, outputs[mode]))
    panels_spec.append(("Clean GT", gt_np))

    t_len, h, w, _ = orig_np.shape
    # Downscale each panel slightly if 2x3 grid would be huge
    cols = 3 if len(panels_spec) > 4 else 2
    rows_n = (len(panels_spec) + cols - 1) // cols
    scale = 0.5 if max(h, w) > 640 else 0.75
    pw = max(16, int(w * scale) // 2 * 2)
    ph = max(16, int(h * scale) // 2 * 2)

    grid_frames = []
    for t in range(t_len):
        canvas = np.zeros((rows_n * ph, cols * pw, 3), dtype=np.uint8)
        for idx, (lbl, seq) in enumerate(panels_spec):
            r, c = divmod(idx, cols)
            pil_p = Image.fromarray(seq[t]).resize((pw, ph), Image.Resampling.BICUBIC)
            panel = make_labeled_panel(np.asarray(pil_p), lbl)
            canvas[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = panel
        grid_frames.append(canvas)
    write_video_rgb(np.stack(grid_frames, axis=0), out_dir / f"{vid_id}_compare.mp4", fps=fps)

    # Save filmstrip PNG: 5 evenly spaced frames across rows = methods
    frame_idxs = np.linspace(0, t_len - 1, 5, dtype=int).tolist()
    strip_specs = [("Input", masked_vis)]
    for mode, label in [
        ("vanilla", "OSOR"),
        ("pixel_flow", "PixelFlow"),
        ("ours", "Ours"),
    ]:
        if mode in outputs:
            strip_specs.append((label, outputs[mode]))
    strip_specs.append(("GT", gt_np))

    sw, sh = pw, ph
    strip = np.zeros((len(strip_specs) * sh, len(frame_idxs) * sw, 3), dtype=np.uint8)
    for r, (lbl, seq) in enumerate(strip_specs):
        for c, fi in enumerate(frame_idxs):
            pil_p = Image.fromarray(seq[fi]).resize((sw, sh), Image.Resampling.BICUBIC)
            tag = f"{lbl} (f={fi})" if c == 0 else f"f={fi}"
            strip[r * sh : (r + 1) * sh, c * sw : (c + 1) * sw] = make_labeled_panel(np.asarray(pil_p), tag)
    Image.fromarray(strip).save(out_dir / f"{vid_id}_filmstrip.png")


def summarize_rows(rows: List[dict], modes: List[str]) -> dict:
    summary = {}
    metrics = (
        "psnr_full", "psnr_mask", "psnr_halo", "masked_mae", "outside_mae",
        "lpips_full", "warp_err_full", "warp_err_edit", "tlpips",
        "seconds", "sec_per_frame", "fps",
    )
    for mode in modes:
        mrows = [r for r in rows if r["mode"] == mode]
        rep = {"videos": len(mrows)}
        for k in metrics:
            vals = [float(r[k]) for r in mrows if r.get(k) not in (None, "")]
            rep[k] = {"mean": fmean(vals) if vals else None, "median": median(vals) if vals else None, "count": len(vals)}
        summary[mode] = rep

    # Paired deltas
    by_mode = {m: {r["video"]: r for r in rows if r["mode"] == m} for m in modes}
    deltas = {}
    for a, b in [
        ("coherent", "vanilla"),
        ("coherent", "ours"),
        ("ours", "vanilla"),
        ("ours", "pixel_flow"),
        ("ours", "mod1_alpha"),
        ("mod1_alpha", "vanilla"),
    ]:
        if a in by_mode and b in by_mode:
            common = sorted(set(by_mode[a]) & set(by_mode[b]))
            if not common:
                continue
            d_rep = {"videos": len(common)}
            for k in ("psnr_full", "psnr_mask", "psnr_halo", "masked_mae", "outside_mae", "lpips_full", "warp_err_full", "warp_err_edit", "tlpips"):
                diffs = [
                    float(by_mode[a][v][k]) - float(by_mode[b][v][k])
                    for v in common
                    if by_mode[a][v].get(k) not in (None, "") and by_mode[b][v].get(k) not in (None, "")
                ]
                if diffs:
                    d_rep[k] = {
                        "mean": fmean(diffs),
                        "better_fraction": fmean(
                            [1.0 if (d > 0 if "psnr" in k else d < 0) else 0.0 for d in diffs]
                        ),
                    }
            deltas[f"{a}_minus_{b}"] = d_rep
    summary["paired_deltas"] = deltas
    return summary


def run_eval(args):
    import lpips

    if args.merge:
        all_rows = []
        for csv_path in sorted(args.output.glob("per-video*.csv")):
            with csv_path.open("r", newline="") as f:
                for r in csv.DictReader(f):
                    all_rows.append(r)
        if not all_rows:
            raise RuntimeError(f"No shard CSVs found in {args.output}")
        # Deduplicate by (video, mode)
        dedup = {(r["video"], r["mode"]): r for r in all_rows}
        merged_rows = [dedup[k] for k in sorted(dedup)]
        all_known = ("vanilla", "pixel_flow", "mod1_alpha", "ours_na", "ours", "coherent")
        modes_present = [m for m in all_known if any(r["mode"] == m for r in merged_rows)]
        with (args.output / "merged-per-video.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(merged_rows[0]))
            writer.writeheader()
            writer.writerows(merged_rows)
        summary = summarize_rows(merged_rows, modes_present)
        text = json.dumps(summary, ensure_ascii=False, indent=2)
        (args.output / "summary.json").write_text(text + "\n")
        print(text)
        return

    vid_ids = list_prove_m_ids(args.prove_dir)
    if args.limit > 0:
        vid_ids = vid_ids[: args.limit]

    shard_idx, shard_total = 0, 1
    if args.shard:
        a, b = args.shard.split("/")
        shard_idx, shard_total = int(a), int(b)
        vid_ids = [v for i, v in enumerate(vid_ids) if i % shard_total == shard_idx]

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    pipe = VideoOSORPipeline(device=args.device, load_flow=True)
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()

    modes = list(args.modes)
    rows = []

    # Warmup on first video's first 2 frames
    if vid_ids:
        v0, _ = read_video_rgb(args.prove_dir / "videos" / f"{vid_ids[0]}.mp4", short_side=args.resolution, max_frames=2)
        m0 = read_mask_video(args.prove_dir / "masks" / f"{vid_ids[0]}.mp4", target_wh=(v0.shape[2], v0.shape[1]), max_frames=2)
        pipe.process_sequence(v0, m0, VideoOSORConfig(mode="ours", seed=args.seed))
        torch.cuda.synchronize(device)

    for idx, vid_id in enumerate(vid_ids):
        v_path = args.prove_dir / "videos" / f"{vid_id}.mp4"
        m_path = args.prove_dir / "masks" / f"{vid_id}.mp4"
        g_path = args.prove_dir / "gts" / f"{vid_id}.mp4"

        orig_np, fps = read_video_rgb(v_path, short_side=args.resolution, max_frames=args.max_frames)
        t_len, h, w, _ = orig_np.shape
        masks_np = read_mask_video(m_path, target_wh=(w, h), max_frames=t_len)
        gt_np, _ = read_video_rgb(g_path, short_side=args.resolution, max_frames=t_len)
        t_min = min(orig_np.shape[0], masks_np.shape[0], gt_np.shape[0])
        orig_np, masks_np, gt_np = orig_np[:t_min], masks_np[:t_min], gt_np[:t_min]

        # Independent GT optical flow for unbiased temporal evaluation
        gt_t = torch.from_numpy(gt_np).permute(0, 3, 1, 2).float() / 255.0
        gt_flows = pipe.flow.compute_sequence_flows(gt_t, masks_t=None, num_iters=12, complete_bg=False)

        # Only precompute input flow when pixel_flow is requested alongside vanilla
        input_flows = None
        flow_seconds = 0.0
        if "pixel_flow" in modes:
            frames_t = torch.from_numpy(orig_np).permute(0, 3, 1, 2).float() / 255.0
            masks_t = (torch.from_numpy(masks_np).unsqueeze(1).float() / 255.0).clamp(0.0, 1.0)
            torch.cuda.synchronize(device)
            t_flow0 = time.perf_counter()
            input_flows = pipe.flow.compute_sequence_flows(
                frames_t, masks_t, batch_size=16, num_iters=8, complete_bg=True, flow_scale=args.flow_scale
            )
            torch.cuda.synchronize(device)
            flow_seconds = time.perf_counter() - t_flow0

        saved_outputs = {}
        vanilla_cache = None
        for mode in modes:
            cfg = VideoOSORConfig(
                mode=mode,
                seed=args.seed,
                noise_corr=args.noise_corr,
                alpha_center_w=args.alpha_center_w,
                edit_flow_beta=args.edit_flow_beta,
                pixel_flow_beta=args.pixel_flow_beta,
                batch_size=args.batch_size,
                flow_scale=args.flow_scale,
            )
            uses_flow = mode in ("pixel_flow", "ours_na", "ours", "coherent")
            if mode == "pixel_flow" and vanilla_cache is not None and input_flows is not None:
                # Exact post-hoc pixel-space EMA over vanilla outputs (identical math, avoids redundant OSOR pass)
                v_out_np, v_sec = vanilla_cache
                torch.cuda.synchronize(device)
                t_ema0 = time.perf_counter()
                out_np = np.empty_like(v_out_np)
                prev_t = None
                for ft in range(t_min):
                    cur_t = torch.from_numpy(v_out_np[ft]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    if ft > 0 and prev_t is not None:
                        f_b = input_flows["flow_b"][ft].to(device)
                        v_b = input_flows["valid_b"][ft].to(device)
                        wp, in_b = warp_tensor(prev_t, f_b, mode="bilinear")
                        bw = cfg.pixel_flow_beta * v_b * in_b
                        cur_t = ((1.0 - bw) * cur_t + bw * wp).clamp(0.0, 1.0)
                    prev_t = cur_t
                    out_np[ft] = (cur_t[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
                torch.cuda.synchronize(device)
                total_sec = v_sec + (time.perf_counter() - t_ema0) + flow_seconds
            else:
                # True end-to-end timing (includes RAFT + diffusion + async atlas overlap)
                out_np, total_sec = pipe.process_sequence(orig_np, masks_np, cfg, precomputed_flows=None)
                if mode == "vanilla":
                    vanilla_cache = (out_np, total_sec)
            sc = evaluate_sequence(out_np, orig_np, gt_np, masks_np, gt_flows, lpips_model, device)
            row = {
                "video": vid_id,
                "mode": mode,
                "frames": t_min,
                "height": h,
                "width": w,
                "seconds": total_sec,
                "flow_seconds": flow_seconds if mode == "pixel_flow" else 0.0,
                "sec_per_frame": total_sec / max(t_min, 1),
                "fps": t_min / max(total_sec, 1e-6),
                **sc,
            }
            rows.append(row)
            if idx < args.save_visuals:
                saved_outputs[mode] = out_np

        if idx < args.save_visuals and saved_outputs:
            save_comparison_assets(vid_id, orig_np, gt_np, masks_np, saved_outputs, args.output / "visuals", fps=fps)

        # Print compact progress line
        v_map = {r["mode"]: r for r in rows[-len(modes):]}
        msg_parts = [f"[{idx + 1}/{len(vid_ids)}] {vid_id} ({t_min}f {w}x{h})"]
        for m in modes:
            r = v_map[m]
            msg_parts.append(
                f"{m}: PSNR={r['psnr_full']:.2f} M={r['psnr_mask']:.2f} H={r['psnr_halo']:.2f} "
                f"Ew={r['warp_err_full']*1000:.2f} Ee={r['warp_err_edit']*1000:.2f} FPS={r['fps']:.1f}"
            )
        print(" | ".join(msg_parts), flush=True)

        # Incremental checkpoint CSV after each video
        csv_name = f"per-video-shard{shard_idx}.csv" if args.shard else "per-video.csv"
        with (args.output / csv_name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    if not args.shard:
        summary = summarize_rows(rows, modes)
        text = json.dumps(summary, ensure_ascii=False, indent=2)
        (args.output / "summary.json").write_text(text + "\n")
        print(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prove-dir", type=Path, default=PROVE_M_DIR)
    parser.add_argument("--modes", nargs="+", default=list(DEFAULT_MODES))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-corr", type=float, default=0.85)
    parser.add_argument("--alpha-center-w", type=float, default=0.50)
    parser.add_argument("--edit-flow-beta", type=float, default=0.50)
    parser.add_argument("--pixel-flow-beta", type=float, default=0.45)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--save-visuals", type=int, default=6)
    parser.add_argument("--shard", type=str, default="")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
