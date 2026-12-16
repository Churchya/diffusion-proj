#!/usr/bin/env python3
"""
Video Object & Effect Removal built on OSOR-SDXL Phase II.

Clean, modular engine usable both for PROVE-M benchmarking and for a web/frontend demo.

Modes:
  - "vanilla"    : Frame-by-frame original OSOR Phase II (stochastic VAE, independent noise, latent blending only)
  - "pixel_flow" : Traditional post-processing baseline (vanilla OSOR + pixel-space optical-flow EMA blending)
  - "mod1_alpha" : Modification 1 only (deterministic VAE + parameter-free Alpha-Guided Pixel Compositing)
  - "ours_na"    : Mod 1 + Flow-Warped Noise + Bidirectional Temporal Alpha Stabilization
  - "ours"       : Mod 1 + Flow-Warped Noise + Bidirectional Temporal Alpha Stabilization
                   + Alpha-scoped pixel fusion (legacy default)
  - "coherent"   : Temporal diffusion and reconstruction from registered background observations
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from osor_enhanced import CompositingConfig, EnhancedOSOR, ROOT, dilate_mask


def probe_video(path: Path) -> Dict[str, float]:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-of", "json",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    stream = json.loads(out)["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / max(float(den), 1.0)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "nb_frames": int(stream.get("nb_frames", 0) or 0),
    }


def target_size(width: int, height: int, short_side: int = 512) -> Tuple[int, int]:
    scale = min(1.0, short_side / min(width, height))
    w = max(16, math.ceil(width * scale / 16) * 16)
    h = max(16, math.ceil(height * scale / 16) * 16)
    return w, h


def read_video_rgb(path: Path, short_side: int = 512, max_frames: int = 0) -> Tuple[np.ndarray, float]:
    """Decode MP4 into uint8 array (T, H, W, 3) resized to target_size (multiples of 16)."""
    info = probe_video(path)
    tw, th = target_size(info["width"], info["height"], short_side=short_side)
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"scale={tw}:{th}:flags=bicubic",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
    ]
    if max_frames > 0:
        cmd += ["-vframes", str(max_frames)]
    cmd.append("-")
    raw = subprocess.check_output(cmd)
    frame_bytes = tw * th * 3
    n_frames = len(raw) // frame_bytes
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, th, tw, 3).copy()
    return arr, info["fps"]


def read_mask_video(path: Path, target_wh: Tuple[int, int], max_frames: int = 0) -> np.ndarray:
    """Decode binary mask MP4 into uint8 array (T, H, W) with values in {0, 255}."""
    tw, th = target_wh
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"scale={tw}:{th}:flags=neighbor",
        "-f", "rawvideo", "-pix_fmt", "gray",
    ]
    if max_frames > 0:
        cmd += ["-vframes", str(max_frames)]
    cmd.append("-")
    raw = subprocess.check_output(cmd)
    frame_bytes = tw * th
    n_frames = len(raw) // frame_bytes
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, th, tw)
    return ((arr >= 128).astype(np.uint8) * 255)


def write_video_rgb(frames: np.ndarray, path: Path, fps: float = 24.0) -> None:
    """Encode uint8 (T, H, W, 3) array to H.264 yuv420p MP4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t, h, w, _ = frames.shape
    # Ensure even dimensions for yuv420p
    ew, eh = w - (w % 2), h - (h % 2)
    if ew != w or eh != h:
        frames = frames[:, :eh, :ew, :]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{ew}x{eh}", "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    proc.communicate(input=np.ascontiguousarray(frames).tobytes())
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def warp_tensor(x: torch.Tensor, flow: torch.Tensor, mode: str = "bilinear") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Warp tensor x (B, C, H, W) using flow (B, 2, H, W) defined in pixel units of (H, W),
    where flow[t -> src](p) points to the corresponding position in src.
    Returns (warped_x, in_bounds_mask).
    """
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=torch.float32),
        torch.arange(w, device=x.device, dtype=torch.float32),
        indexing="ij",
    )
    grid_x = xx.unsqueeze(0).expand(b, -1, -1) + flow[:, 0]
    grid_y = yy.unsqueeze(0).expand(b, -1, -1) + flow[:, 1]

    in_bounds = (
        (grid_x >= 0.0) & (grid_x <= (w - 1.0)) &
        (grid_y >= 0.0) & (grid_y <= (h - 1.0))
    ).unsqueeze(1).float()

    norm_x = 2.0 * grid_x / max(w - 1, 1) - 1.0
    norm_y = 2.0 * grid_y / max(h - 1, 1) - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1)

    warped = F.grid_sample(
        x.float(), grid, mode=mode, padding_mode="border", align_corners=True
    ).to(x.dtype)
    return warped, in_bounds


def complete_background_flow(flow: torch.Tensor, mask: torch.Tensor, dilate_px: int = 12) -> torch.Tensor:
    """
    Replace foreground-contaminated optical flow inside the dilated object mask
    with a global 2D affine flow fitted on unmasked background pixels.
    """
    _, _, h, w = flow.shape
    fg = dilate_mask(mask.float(), dilate_px) > 0.5
    bg = (~fg)[0, 0]
    bg_count = int(bg.sum().item())
    if bg_count < 64 or fg.sum().item() == 0:
        return flow

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=flow.device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, device=flow.device, dtype=torch.float32),
        indexing="ij",
    )
    bg_idx = bg.nonzero(as_tuple=False)
    if bg_idx.shape[0] > 4096:
        step = max(1, bg_idx.shape[0] // 4096)
        bg_idx = bg_idx[::step]
    ys = bg_idx[:, 0]
    xs = bg_idx[:, 1]

    A = torch.stack([xx[ys, xs], yy[ys, xs], torch.ones_like(xs, dtype=torch.float32)], dim=1)  # (N, 3)
    B = torch.stack([flow[0, 0, ys, xs], flow[0, 1, ys, xs]], dim=1)  # (N, 2)
    try:
        sol = torch.linalg.lstsq(A, B).solution  # (3, 2)
    except RuntimeError:
        return flow

    # One IRLS-style trim step to ignore moving shadows or residual outliers in background
    pred_bg = A @ sol
    res = torch.linalg.norm(pred_bg - B, dim=1)
    thresh = torch.quantile(res, 0.8) + 1e-3
    inliers = res <= thresh
    if int(inliers.sum().item()) >= 32:
        try:
            sol = torch.linalg.lstsq(A[inliers], B[inliers]).solution
        except RuntimeError:
            pass

    full_dx = sol[0, 0] * xx + sol[1, 0] * yy + sol[2, 0]
    full_dy = sol[0, 1] * xx + sol[1, 1] * yy + sol[2, 1]
    affine_flow = torch.stack([full_dx, full_dy], dim=0).unsqueeze(0)

    fg_f = fg.float()
    return flow * (1.0 - fg_f) + affine_flow * fg_f


class RAFTFlowEstimator:
    """Wrapper around torchvision's built-in RAFT-Large optical flow model."""

    def __init__(self, device: str = "cuda:0"):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

        self.device = torch.device(device)
        self.model = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).to(self.device).eval()

    @torch.inference_mode()
    def compute_pair(self, img_a: torch.Tensor, img_b: torch.Tensor, num_iters: int = 12) -> torch.Tensor:
        """
        Compute dense optical flow from img_a -> img_b.
        img_a, img_b: (B, 3, H, W) float in [0, 1], H and W divisible by 8.
        """
        a = img_a.to(self.device).float() * 2.0 - 1.0
        b = img_b.to(self.device).float() * 2.0 - 1.0
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            flow = self.model(a, b, num_flow_updates=num_iters)[-1]
        return flow.float()

    @torch.inference_mode()
    def compute_sequence_flows(
        self,
        frames_t: torch.Tensor,
        masks_t: Optional[torch.Tensor] = None,
        batch_size: int = 8,
        num_iters: int = 12,
        complete_bg: bool = True,
        flow_scale: float = 1.0,
        check_time=None,
    ) -> Dict[str, List[Optional[torch.Tensor]]]:
        """
        Compute bidirectional adjacent flows for a sequence frames_t: (T, 3, H, W) in [0, 1].
        Returns dict with CPU/GPU lists of length T:
          - flow_b[t]: flow from t -> t-1 (None for t=0)
          - flow_f[t]: flow from t -> t+1 (None for t=T-1)
          - valid_b[t]: occlusion-free validity mask for warping t-1 -> t
          - valid_f[t]: occlusion-free validity mask for warping t+1 -> t
        """
        t_len, _, h, w = frames_t.shape
        use_scaled = flow_scale < 0.99 and min(h, w) >= 128
        if use_scaled:
            sh = max(64, int(round(h * flow_scale / 8.0)) * 8)
            sw = max(64, int(round(w * flow_scale / 8.0)) * 8)
            work_frames = F.interpolate(frames_t, size=(sh, sw), mode="bilinear", align_corners=False)
            scale_x = float(w) / float(sw)
            scale_y = float(h) / float(sh)
        else:
            work_frames = frames_t
            scale_x = 1.0
            scale_y = 1.0

        flow_b: List[Optional[torch.Tensor]] = [None] * t_len
        flow_f: List[Optional[torch.Tensor]] = [None] * t_len
        valid_b: List[Optional[torch.Tensor]] = [None] * t_len
        valid_f: List[Optional[torch.Tensor]] = [None] * t_len

        for start in range(0, t_len - 1, batch_size):
            if check_time is not None:
                check_time()
            end = min(start + batch_size, t_len - 1)
            prev_imgs = work_frames[start:end]          # t
            next_imgs = work_frames[start + 1 : end + 1]  # t+1
            fb = self.compute_pair(next_imgs, prev_imgs, num_iters=num_iters)  # (t+1) -> t
            ff = self.compute_pair(prev_imgs, next_imgs, num_iters=num_iters)  # t -> (t+1)
            if use_scaled:
                fb = F.interpolate(fb, size=(h, w), mode="bilinear", align_corners=False)
                ff = F.interpolate(ff, size=(h, w), mode="bilinear", align_corners=False)
                fb[:, 0] *= scale_x
                fb[:, 1] *= scale_y
                ff[:, 0] *= scale_x
                ff[:, 1] *= scale_y

            for i in range(end - start):
                idx = start + i  # pair (idx, idx+1)
                f_b = fb[i : i + 1]  # (idx+1) -> idx
                f_f = ff[i : i + 1]  # idx -> (idx+1)

                # Forward-backward consistency before background completion
                wf_b, in_b = warp_tensor(f_f, f_b)
                err_b = torch.linalg.norm(f_b + wf_b, dim=1, keepdim=True)
                mag_b = torch.linalg.norm(f_b, dim=1, keepdim=True) + torch.linalg.norm(wf_b, dim=1, keepdim=True)
                v_b = ((err_b < (0.01 * mag_b + 0.75)).float() * in_b)

                wf_f, in_f = warp_tensor(f_b, f_f)
                err_f = torch.linalg.norm(f_f + wf_f, dim=1, keepdim=True)
                mag_f = torch.linalg.norm(f_f, dim=1, keepdim=True) + torch.linalg.norm(wf_f, dim=1, keepdim=True)
                v_f = ((err_f < (0.01 * mag_f + 0.75)).float() * in_f)

                if complete_bg and masks_t is not None:
                    m_next = masks_t[idx + 1 : idx + 2].to(self.device)
                    m_prev = masks_t[idx : idx + 1].to(self.device)
                    f_b = complete_background_flow(f_b, m_next)
                    f_f = complete_background_flow(f_f, m_prev)
                    # Inside the masked region we trust the completed background affine flow
                    fg_next = (dilate_mask(m_next.float(), 8) > 0.5).float()
                    fg_prev = (dilate_mask(m_prev.float(), 8) > 0.5).float()
                    _, in_b2 = warp_tensor(torch.ones_like(fg_next), f_b)
                    _, in_f2 = warp_tensor(torch.ones_like(fg_prev), f_f)
                    v_b = torch.maximum(v_b, fg_next) * in_b2
                    v_f = torch.maximum(v_f, fg_prev) * in_f2

                flow_b[idx + 1] = f_b.cpu()
                flow_f[idx] = f_f.cpu()
                valid_b[idx + 1] = v_b.cpu()
                valid_f[idx] = v_f.cpu()

        return {"flow_b": flow_b, "flow_f": flow_f, "valid_b": valid_b, "valid_f": valid_f}


def downsample_flow(flow: torch.Tensor, scale: int = 8) -> torch.Tensor:
    h, w = flow.shape[-2] // scale, flow.shape[-1] // scale
    return F.interpolate(flow.float(), size=(h, w), mode="bilinear", align_corners=False) / float(scale)


def downsample_mask(mask: torch.Tensor, scale: int = 8) -> torch.Tensor:
    h, w = mask.shape[-2] // scale, mask.shape[-1] // scale
    return F.interpolate(mask.float(), size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)


@dataclass
class VideoOSORConfig:
    mode: str = "ours"  # coherent | vanilla | pixel_flow | mod1_alpha | ours_na | ours
    seed: int = 42
    noise_corr: float = 0.85          # Warped noise temporal correlation rho
    alpha_center_w: float = 0.50      # Bidirectional temporal alpha center weight
    edit_flow_beta: float = 0.50      # Alpha-scoped temporal fusion (ours and coherent)
    pixel_flow_beta: float = 0.45     # Full-frame pixel-space EMA weight (baseline mode="pixel_flow")
    visible_refine: bool = False  # optional, ours only; use two-sided observed RGB
    atlas_refine: bool = False    # legacy equivalent: ours + atlas_refine == coherent
    batch_size: int = 4           # Mini-batch size for batched UNet + VAE in ours/coherent
    flow_scale: float = 0.5       # Optical flow resolution scale for ours/coherent (0.5 = 4x faster RAFT)


class VideoOSORPipeline:
    """End-to-end video object & effect removal pipeline."""

    def __init__(self, device: str = "cuda:0", root: Path = ROOT, load_flow: bool = True):
        self.device = torch.device(device)
        self.osor = EnhancedOSOR(device=device, root=root)
        self.flow = RAFTFlowEstimator(device=device) if load_flow else None

    @torch.inference_mode()
    def process_sequence(
        self,
        frames_np: np.ndarray,
        masks_np: np.ndarray,
        cfg: VideoOSORConfig,
        precomputed_flows: Optional[Dict[str, List[Optional[torch.Tensor]]]] = None,
        *,
        flow_batch_size: int = 8,
        check_time=None,
    ) -> Tuple[np.ndarray, float]:
        """
        Process video frames (T, H, W, 3) uint8 and binary masks (T, H, W) uint8.
        Returns (output_frames_uint8, inference_seconds).
        """
        if cfg.atlas_refine and cfg.visible_refine:
            raise ValueError("atlas_refine and visible_refine are mutually exclusive")
        if cfg.atlas_refine and cfg.mode != "ours":
            raise ValueError("atlas refinement requires mode=ours")
        if cfg.visible_refine and cfg.mode != "ours":
            raise ValueError("visible refinement requires mode=ours")
        if masks_np.shape != frames_np.shape[:3]:
            raise ValueError("a matching mask is required for every input frame")
        reconstruct = cfg.mode == "coherent" or cfg.atlas_refine
        if reconstruct:
            from background_atlas import _register as register_atlas, refine_atlas
        t_len, h, w, _ = frames_np.shape
        frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
        masks_t = (torch.from_numpy(masks_np).unsqueeze(1).float() / 255.0).clamp(0.0, 1.0)

        temporal_fusion = cfg.mode in ("coherent", "ours")
        needs_flow = temporal_fusion or cfg.mode in ("pixel_flow", "ours_na")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        # Overlap CPU background-atlas registration with GPU RAFT + OSOR diffusion!
        reg_executor = None
        reg_future = None
        if reconstruct and t_len >= 4 and min(h, w) >= 16 and (masks_np != 0).any():
            reg_executor = ThreadPoolExecutor(max_workers=1)
            reg_future = reg_executor.submit(register_atlas, frames_np, masks_np != 0)

        try:
            flows = precomputed_flows
            if needs_flow and flows is None:
                assert self.flow is not None, "RAFT flow estimator not loaded"
                f_scale = cfg.flow_scale if self.device.type == "cuda" else 1.0
                if f_scale < 0.99:
                    fb_size = max(flow_batch_size, 16) if flow_batch_size == 8 else flow_batch_size
                    flows = self.flow.compute_sequence_flows(
                        frames_t, masks_t, batch_size=fb_size, num_iters=8, complete_bg=True,
                        flow_scale=f_scale, check_time=check_time,
                    )
                else:
                    flows = self.flow.compute_sequence_flows(
                        frames_t, masks_t, num_iters=8, complete_bg=True,
                        batch_size=flow_batch_size, check_time=check_time,
                    )

            outputs = np.empty_like(frames_np)
            bs = max(1, int(cfg.batch_size)) if self.device.type == "cuda" else 1
            lh, lw = h // 8, w // 8

            if cfg.mode in ("vanilla", "pixel_flow", "mod1_alpha"):
                comp = CompositingConfig(
                    enabled=(cfg.mode == "mod1_alpha"),
                    deterministic_vae=(cfg.mode == "mod1_alpha"),
                )
                prev_out_t: Optional[torch.Tensor] = None
                for s in range(0, t_len, bs):
                    if check_time is not None:
                        check_time()
                    e = min(s + bs, t_len)
                    lq_b = frames_t[s:e].to(self.device)
                    m_b = masks_t[s:e].to(self.device)
                    if bs == 1:
                        raw = self.osor.predict_raw(
                            lq_b, m_b,
                            deterministic_vae=comp.deterministic_vae,
                            seed=cfg.seed + s,
                        )
                    else:
                        vn_list = []
                        n_list = []
                        for t in range(s, e):
                            g = torch.Generator(device=self.device).manual_seed(cfg.seed + t)
                            if not comp.deterministic_vae:
                                vn_list.append(torch.randn((1, 4, lh, lw), generator=g, device=self.device, dtype=torch.float32))
                            n_list.append(torch.randn((1, 4, lh, lw), generator=g, device=self.device, dtype=torch.float32))
                        raw = self.osor.predict_raw(
                            lq_b, m_b,
                            noise=torch.cat(n_list, dim=0),
                            vae_noise=(torch.cat(vn_list, dim=0) if vn_list else None),
                            deterministic_vae=comp.deterministic_vae,
                        )

                    if comp.enabled:
                        alpha_px_b = F.interpolate(raw["alpha_latent"], size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
                        x_out_b = (alpha_px_b * raw["x_dec"] + (1.0 - alpha_px_b) * lq_b).clamp(0.0, 1.0)
                    else:
                        x_out_b = raw["x_dec"]

                    for i in range(e - s):
                        t = s + i
                        x_out = x_out_b[i : i + 1]
                        if cfg.mode == "pixel_flow" and t > 0 and prev_out_t is not None:
                            f_b = flows["flow_b"][t].to(self.device)
                            v_b = flows["valid_b"][t].to(self.device)
                            warped_prev, in_b = warp_tensor(prev_out_t, f_b, mode="bilinear")
                            blend_w = cfg.pixel_flow_beta * v_b * in_b
                            x_out = (1.0 - blend_w) * x_out + blend_w * warped_prev

                        prev_out_t = x_out
                        outputs[t] = (x_out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                return outputs, time.perf_counter() - t0

            # --- Diffusion-native modes: "ours_na", "ours" and "coherent" ---
            # Step 1a: Pre-generate all variance-preserving flow-warped noises sequentially (~20ms)
            gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
            noises: List[torch.Tensor] = []
            prev_noise: Optional[torch.Tensor] = None
            for t in range(t_len):
                fresh_noise = torch.randn((1, 4, lh, lw), generator=gen, device=self.device, dtype=torch.float32)
                if t == 0 or prev_noise is None:
                    noise = fresh_noise
                else:
                    f_b_lat = downsample_flow(flows["flow_b"][t].to(self.device), scale=8)
                    v_b_lat = downsample_mask(flows["valid_b"][t].to(self.device), scale=8)
                    warped_noise, in_b = warp_tensor(prev_noise, f_b_lat, mode="bilinear")
                    w_std = warped_noise.std(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
                    warped_noise = (warped_noise - warped_noise.mean(dim=(-2, -1), keepdim=True)) / w_std
                    w_corr = (cfg.noise_corr * v_b_lat * in_b).clamp(0.0, 0.95)
                    noise = w_corr * warped_noise + torch.sqrt((1.0 - w_corr * w_corr).clamp(min=0.0)) * fresh_noise
                prev_noise = noise
                noises.append(noise.cpu())

            # Step 1b: Batched one-step diffusion (VAE encode + UNet + scheduler step)
            z_lqs: List[torch.Tensor] = []
            z_preds: List[torch.Tensor] = []
            alphas: List[torch.Tensor] = []
            for s in range(0, t_len, bs):
                if check_time is not None:
                    check_time()
                e = min(s + bs, t_len)
                lq_b = frames_t[s:e].to(self.device)
                m_b = masks_t[s:e].to(self.device)
                n_b = torch.cat(noises[s:e], dim=0).to(self.device)
                raw = self.osor.predict_raw(lq_b, m_b, noise=n_b, deterministic_vae=True, decode=False)
                for i in range(e - s):
                    z_lqs.append(raw["z_lq"][i : i + 1].cpu())
                    z_preds.append(raw["z_pred"][i : i + 1].cpu())
                    alphas.append(raw["alpha_latent"][i : i + 1].cpu())

            # Pass 2: One-Sided Bidirectional Temporal Effect-Alpha Stabilization
            smooth_alphas: List[torch.Tensor] = []
            side_w = (1.0 - cfg.alpha_center_w) / 2.0
            for t in range(t_len):
                a_cur = alphas[t].to(self.device)
                acc = cfg.alpha_center_w * a_cur
                w_sum = torch.full_like(a_cur, cfg.alpha_center_w)

                if t > 0:
                    f_b_lat = downsample_flow(flows["flow_b"][t].to(self.device), scale=8)
                    v_b_lat = downsample_mask(flows["valid_b"][t].to(self.device), scale=8)
                    a_prev_w, in_b = warp_tensor(alphas[t - 1].to(self.device), f_b_lat, mode="bilinear")
                    wp = side_w * v_b_lat * in_b
                    acc = acc + wp * a_prev_w
                    w_sum = w_sum + wp

                if t + 1 < t_len:
                    f_f_lat = downsample_flow(flows["flow_f"][t].to(self.device), scale=8)
                    v_f_lat = downsample_mask(flows["valid_f"][t].to(self.device), scale=8)
                    a_next_w, in_f = warp_tensor(alphas[t + 1].to(self.device), f_f_lat, mode="bilinear")
                    wn = side_w * v_f_lat * in_f
                    acc = acc + wn * a_next_w
                    w_sum = w_sum + wn

                avg_alpha = (acc / w_sum.clamp(min=1e-6)).clamp(0.0, 1.0)
                mask_lat = F.max_pool2d(masks_t[t : t + 1].to(self.device), kernel_size=8, stride=8)
                safe_alpha = torch.maximum(torch.maximum(a_cur, mask_lat), avg_alpha)
                smooth_alphas.append(safe_alpha.cpu())

            # Pass 3: Batched VAE Decode + Alpha-Guided Pixel Compositing + Alpha-Scoped Bicubic Flow Fusion
            comp = CompositingConfig(enabled=True, deterministic_vae=True, union_input_mask=True)
            prev_out_t: Optional[torch.Tensor] = None
            for s in range(0, t_len, bs):
                if check_time is not None:
                    check_time()
                e = min(s + bs, t_len)
                lq_b = frames_t[s:e].to(self.device)
                m_b = masks_t[s:e].to(self.device)
                zlq_b = torch.cat(z_lqs[s:e], dim=0).to(self.device)
                zpred_b = torch.cat(z_preds[s:e], dim=0).to(self.device)
                alat_b = torch.cat(smooth_alphas[s:e], dim=0).to(self.device)

                x_out_b, alpha_px_b = self.osor.decode_with_alpha(lq_b, m_b, zlq_b, zpred_b, alat_b, comp)
                alpha_px_b = torch.maximum(alpha_px_b, m_b)

                for i in range(e - s):
                    t = s + i
                    x_out = x_out_b[i : i + 1]
                    alpha_px = alpha_px_b[i : i + 1]
                    if temporal_fusion and t > 0 and prev_out_t is not None and cfg.edit_flow_beta > 0.0:
                        f_b = flows["flow_b"][t].to(self.device)
                        v_b = flows["valid_b"][t].to(self.device)
                        warped_prev, in_b = warp_tensor(prev_out_t, f_b, mode="bicubic")
                        warped_prev = warped_prev.clamp(0.0, 1.0)
                        fuse_w = (cfg.edit_flow_beta * alpha_px * v_b * in_b).clamp(0.0, 0.80)
                        x_out = ((1.0 - fuse_w) * x_out + fuse_w * warped_prev).clamp(0.0, 1.0)

                    prev_out_t = x_out
                    outputs[t] = (x_out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

            if cfg.visible_refine:
                from visible_refine import refine
                outputs = refine(frames_np, masks_np, outputs, flows)
            elif reconstruct:
                if check_time is not None:
                    check_time()
                pre_reg = None
                if reg_future is not None:
                    try:
                        pre_reg = reg_future.result()
                    except np.linalg.LinAlgError:
                        pre_reg = None
                outputs = refine_atlas(
                    frames_np, masks_np, outputs,
                    pre_registered=pre_reg,
                    device=(self.device if self.device.type == "cuda" else None),
                )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return outputs, time.perf_counter() - t0
        finally:
            if reg_executor is not None:
                reg_executor.shutdown(wait=False)

    def remove_video_file(
        self,
        video_path: Path,
        mask_path: Path,
        output_path: Path,
        mode: str = "ours",
        short_side: int = 512,
        seed: int = 42,
        visible_refine: bool = False,
        atlas_refine: bool = False,
    ) -> Dict[str, float]:
        """High-level file-to-file API ready for a frontend demo backend."""
        frames, fps = read_video_rgb(Path(video_path), short_side=short_side)
        h, w = frames.shape[1], frames.shape[2]
        masks = read_mask_video(Path(mask_path), target_wh=(w, h), max_frames=frames.shape[0])
        cfg = VideoOSORConfig(
            mode=mode, seed=seed, visible_refine=visible_refine, atlas_refine=atlas_refine,
        )
        out_frames, elapsed = self.process_sequence(frames, masks, cfg)
        write_video_rgb(out_frames, Path(output_path), fps=fps)
        return {
            "frames": int(frames.shape[0]),
            "width": int(w),
            "height": int(h),
            "seconds": float(elapsed),
            "fps": float(frames.shape[0] / max(elapsed, 1e-6)),
        }
