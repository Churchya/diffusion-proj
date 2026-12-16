#!/usr/bin/env python3
"""
OSOR-Video / Enhanced OSOR inference module.

Clean, reusable inference wrapper over OSOR-SDXL Phase II supporting:
  1. Deterministic VAE encoding (.mode() instead of stochastic .sample())
  2. Effect-aware Alpha-Guided Pixel Compositing (preserves untouched background pixels)
  3. Video temporal consistency via:
     - Optical-flow Warped Noise initialization (for 1-step diffusion)
     - Optical-flow Temporal Alpha Stabilization (stabilizes shadow/reflection boundaries)
     - Optional Pixel-space Flow Blending baseline (for ablation comparison)
"""

from __future__ import annotations

import importlib.util
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
UPSTREAM = ROOT / "upstream" / "osor-sdxlinpainting"


def _source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gaussian_kernel1d(radius: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def gaussian_blur_2d(x: torch.Tensor, radius: int, sigma: Optional[float] = None) -> torch.Tensor:
    if radius <= 0:
        return x
    if sigma is None:
        sigma = max(radius / 2.0, 1.0)
    k1d = _gaussian_kernel1d(radius, sigma, x.device, x.dtype)
    c = x.shape[1]
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    out = F.conv2d(out, kx, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode="reflect")
    out = F.conv2d(out, ky, groups=c)
    return out


def dilate_mask(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    k = 2 * radius + 1
    return F.max_pool2d(x, kernel_size=k, stride=1, padding=radius)


def build_pixel_alpha(
    alpha_latent: torch.Tensor,
    mask_pixel: torch.Tensor,
    height: int,
    width: int,
    low_thresh: float = 0.05,
    high_thresh: float = 0.45,
    dilate_px: int = 4,
    blur_px: int = 7,
    union_input_mask: bool = True,
) -> torch.Tensor:
    """Convert OSOR's latent soft alpha map into a clean pixel-space compositing matte in [0, 1]."""
    alpha_up = F.interpolate(alpha_latent.float(), size=(height, width), mode="bilinear", align_corners=False)
    if high_thresh > low_thresh:
        alpha_clean = ((alpha_up - low_thresh) / (high_thresh - low_thresh)).clamp(0.0, 1.0)
    else:
        alpha_clean = alpha_up.clamp(0.0, 1.0)

    if union_input_mask:
        mask_f = mask_pixel.float().clamp(0.0, 1.0)
        alpha_clean = torch.maximum(alpha_clean, mask_f)

    if dilate_px > 0:
        alpha_clean = dilate_mask(alpha_clean, dilate_px)
    if blur_px > 0:
        alpha_clean = gaussian_blur_2d(alpha_clean, radius=blur_px)
    return alpha_clean.clamp(0.0, 1.0)


@dataclass
class CompositingConfig:
    enabled: bool = True
    deterministic_vae: bool = True
    low_thresh: float = 0.0
    high_thresh: float = 1.0
    dilate_px: int = 0
    blur_px: int = 0
    union_input_mask: bool = False


class EnhancedOSOR:
    """Wrapper around OSOR-SDXL Phase II exposing latent, alpha, and custom-noise hooks."""

    def __init__(self, device: str = "cuda:0", root: Path = ROOT):
        from omegaconf import OmegaConf

        self.root = Path(root)
        self.assets = self.root / "assets"
        self.upstream = self.root / "upstream" / "osor-sdxlinpainting"
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)

        config = OmegaConf.load(self.upstream / "configs" / "phase2.yaml").model
        model_dir = str((self.assets / "sdxl").resolve())
        weights = self.assets / "osor-phase2.pth"
        prompt_cache = self.assets / "prompt-embeds.pt"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        if not prompt_cache.is_file():
            cache = _source_module("osor_cache_prompts", self.upstream / "scripts" / "cache_prompts.py")
            with tempfile.TemporaryDirectory(prefix="osor-prompt-", dir=self.assets) as directory:
                temporary = Path(directory)
                temp_embed = temporary / "embeds.pt"
                cache_config = OmegaConf.create({"model": {
                    "sdxl_base": model_dir,
                    "fixed_prompt": config.fixed_prompt,
                    "prompt_embeds_path": str(temp_embed),
                }})
                config_file = temporary / "config.yaml"
                OmegaConf.save(cache_config, config_file)
                cache.cache_prompts(str(config_file))
                try:
                    prompt_cache.hardlink_to(temp_embed)
                except FileExistsError:
                    pass
            torch.cuda.empty_cache()

        upstream_mod = _source_module("osor_inference_enhance", self.upstream / "scripts" / "inference_enhance.py")
        self.model = upstream_mod.SDXLInferenceEnhance(
            base_model_path=model_dir,
            weight_path=str(weights),
            prompt_embeds_path=str(prompt_cache),
            lora_modules=list(config.lora.modules),
            lora_rank=config.lora.rank,
            model_t=config.model_t,
            device=str(self.device),
            weight_dtype=torch.bfloat16,
        )
        self.weight_dtype = self.model.weight_dtype

    @torch.inference_mode()
    def predict_raw(
        self,
        lq: torch.Tensor,
        mask: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        deterministic_vae: bool = True,
        seed: Optional[int] = None,
        override_alpha_latent: Optional[torch.Tensor] = None,
        decode: bool = True,
        vae_noise: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Single-frame or batched OSOR Phase II pass with full access to intermediate latents & alpha.

        Args:
            lq: (B, 3, H, W) float in [0, 1]
            mask: (B, 1, H, W) float in [0, 1]
            noise: optional (B, 4, H/8, W/8) Gaussian noise tensor
            vae_noise: optional (B, 4, H/8, W/8) standard normal sample for batched stochastic VAE
        Returns:
            dict with keys: x_dec, z_lq, z_pred, alpha_latent, noise
        """
        if seed is not None:
            torch.manual_seed(seed)

        lq_norm = (lq.to(self.device) * 2.0 - 1.0).to(self.weight_dtype)
        dist = self.model.vae.encode(lq_norm).latent_dist
        if deterministic_vae:
            z_lq = dist.mode()
        elif vae_noise is not None:
            z_lq = dist.mean + dist.std * vae_noise.to(device=self.device, dtype=dist.mean.dtype)
        else:
            z_lq = dist.sample()
        z_lq = z_lq * self.model.vae.config.scaling_factor
        bs = z_lq.shape[0]

        mask_latent = F.max_pool2d(mask.to(self.device).float(), kernel_size=8, stride=8).to(self.weight_dtype)

        if noise is None:
            noise = torch.randn_like(z_lq, device=self.device, dtype=self.weight_dtype)
        else:
            noise = noise.to(device=self.device, dtype=self.weight_dtype)

        timesteps = torch.full((bs,), self.model.model_t, dtype=torch.long, device=self.device)
        z = self.model.scheduler.add_noise(z_lq, noise, timesteps)
        z_in = torch.cat([z, mask_latent, z_lq], dim=1)

        prompt_embeds, pooled_prompt_embeds = self.model.prompt_embedder.get_embeddings(bs)
        height, width = lq.shape[-2:]
        time_ids = torch.tensor(
            [[height, width, 0, 0, height, width]], dtype=z_lq.dtype, device=self.device
        ).repeat(bs, 1)
        added_cond_kwargs = {"text_embeds": pooled_prompt_embeds, "time_ids": time_ids}

        eps, mask_logits = self.model.G(
            z_in,
            timesteps,
            added_cond_kwargs=added_cond_kwargs,
            encoder_hidden_states=prompt_embeds,
        )
        alpha_latent = torch.sigmoid(mask_logits)
        z_pred = self.model.scheduler.step(eps, int(self.model.model_t), z).pred_original_sample

        alpha_use = override_alpha_latent.to(self.weight_dtype) if override_alpha_latent is not None else alpha_latent
        z_out = z_pred * alpha_use + z_lq * (1.0 - alpha_use)

        if decode:
            x_dec = self.model.vae.decode(z_out.to(self.weight_dtype) / self.model.vae.config.scaling_factor).sample.float()
            x_dec = ((x_dec + 1.0) / 2.0).clamp(0.0, 1.0)
        else:
            x_dec = None

        return {
            "x_dec": x_dec,
            "z_lq": z_lq,
            "z_pred": z_pred,
            "alpha_latent": alpha_latent.float(),
            "noise": noise.float(),
        }

    @torch.inference_mode()
    def decode_with_alpha(
        self,
        lq: torch.Tensor,
        mask: torch.Tensor,
        z_lq: torch.Tensor,
        z_pred: torch.Tensor,
        alpha_latent: torch.Tensor,
        comp: CompositingConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode latent blend with a (possibly temporally smoothed) alpha_latent and composite in pixel space."""
        alpha_w = alpha_latent.to(device=self.device, dtype=self.weight_dtype)
        z_out = z_pred * alpha_w + z_lq * (1.0 - alpha_w)
        x_dec = self.model.vae.decode(z_out.to(self.weight_dtype) / self.model.vae.config.scaling_factor).sample.float()
        x_dec = ((x_dec + 1.0) / 2.0).clamp(0.0, 1.0)

        if not comp.enabled:
            alpha_px = F.interpolate(alpha_latent.float(), size=lq.shape[-2:], mode="bilinear", align_corners=False)
            return x_dec, alpha_px

        h, w = lq.shape[-2:]
        alpha_px = build_pixel_alpha(
            alpha_latent=alpha_latent,
            mask_pixel=mask.to(self.device),
            height=h,
            width=w,
            low_thresh=comp.low_thresh,
            high_thresh=comp.high_thresh,
            dilate_px=comp.dilate_px,
            blur_px=comp.blur_px,
            union_input_mask=comp.union_input_mask,
        )
        x_orig = lq.to(self.device).float()
        x_out = alpha_px * x_dec + (1.0 - alpha_px) * x_orig
        return x_out.clamp(0.0, 1.0), alpha_px

    @torch.inference_mode()
    def remove_image(
        self,
        image: Image.Image,
        mask: Image.Image,
        seed: int = 42,
        comp: Optional[CompositingConfig] = None,
    ) -> Tuple[Image.Image, Image.Image]:
        """High-level PIL API for both CORNE-Val evaluation and frontend demo."""
        if comp is None:
            comp = CompositingConfig()
        lq = to_tensor(image.convert("RGB")).unsqueeze(0).to(self.device)
        m = to_tensor(mask.convert("L")).unsqueeze(0).to(self.device)
        raw = self.predict_raw(lq, m, deterministic_vae=comp.deterministic_vae, seed=seed)
        if comp.enabled:
            h, w = lq.shape[-2:]
            alpha_px = build_pixel_alpha(
                alpha_latent=raw["alpha_latent"],
                mask_pixel=m,
                height=h,
                width=w,
                low_thresh=comp.low_thresh,
                high_thresh=comp.high_thresh,
                dilate_px=comp.dilate_px,
                blur_px=comp.blur_px,
                union_input_mask=comp.union_input_mask,
            )
            x_out = (alpha_px * raw["x_dec"] + (1.0 - alpha_px) * lq).clamp(0.0, 1.0)
        else:
            x_out = raw["x_dec"]
            alpha_px = F.interpolate(raw["alpha_latent"], size=lq.shape[-2:], mode="bilinear", align_corners=False)

        out_np = (x_out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        alpha_np = (alpha_px[0, 0].cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_np), Image.fromarray(alpha_np)
