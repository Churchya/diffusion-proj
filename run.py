#!/usr/bin/env python3
# 进入 /root/autodl-tmp/clh/code/osor
# 运行：python run.py --backend osor --limit 8
# 用同一批 CORNE-Val 图片比较一步扩散与普通扩散，测量物体和阴影擦除效果。

import argparse
import importlib.util
import json
import math
import random
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
UPSTREAM = ROOT / "upstream" / "osor-sdxlinpainting"
MASK_GROUPS = ("object", "effect", "eroded")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__ or "CORNE-Val 物体和阴影擦除")
    parser.add_argument("--backend", choices=("sdxl", "osor", "objectclear"))
    parser.add_argument("--inspect", action="store_true", help="只检查发布数据的文件配对")
    parser.add_argument("--masks", nargs="+", choices=MASK_GROUPS, default=MASK_GROUPS)
    parser.add_argument("--limit", type=int, default=0, help="0 表示使用全部可配对样本")
    parser.add_argument("--offset", type=int, default=0, help="跳过固定排序中的前 N 个样本")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=512, help="输入短边上限")
    parser.add_argument("--steps", type=int, default=25, help="普通 SDXL 的去噪步数")
    parser.add_argument("--objectclear-steps", type=int, default=20)
    parser.add_argument("--objectclear-guidance", type=float, default=1.0)
    parser.add_argument("--erosion", type=int, default=4, help="在模型输入分辨率上的腐蚀半径")
    parser.add_argument("--lpips", action="store_true", help="额外算全图 AlexNet LPIPS")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="必须是尚未创建的新目录")
    args = parser.parse_args()
    if args.inspect:
        return args
    if (not args.backend or args.limit < 0 or args.offset < 0 or args.resolution < 64
            or min(args.steps, args.objectclear_steps, args.erosion) < 1):
        parser.error("指定 backend，且要求 limit/offset >= 0、resolution >= 64、steps/erosion >= 1")
    return args


def load_manifest():
    data = ASSETS / "corne"
    effect_dir = "mask_eff" if (data / "mask_eff").is_dir() else "mask-check"
    dirs = ("shot", "bg", "mask_sam", effect_dir)
    maps = [{str(path.relative_to(data / folder).with_suffix("")): path
             for path in (data / folder).rglob("*")
             if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}}
            for folder in dirs]
    complete = set.intersection(*(set(paths) for paths in maps))
    unmatched = sorted(set.union(*(set(paths) for paths in maps)) - complete)
    print(json.dumps({"files": dict(zip(dirs, map(len, maps))),
                      "paired": len(complete), "unmatched_ids": unmatched}, ensure_ascii=False))
    if not complete:
        raise RuntimeError("未找到完整的 CORNE-Val 图像与标注，请检查 assets/corne。")
    return {sample: tuple(paths[sample] for paths in maps) for sample in sorted(complete)}


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_backend(args):
    import torch
    from omegaconf import OmegaConf

    config = OmegaConf.load(UPSTREAM / "configs" / "phase2.yaml").model
    model_dir = str((ASSETS / "sdxl").resolve())
    prompt = config.fixed_prompt
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    if args.backend == "objectclear":
        import sys

        sys.path.insert(0, str(ROOT / ".objectclear-deps"))
        sys.path.insert(0, str(ROOT / "objectclear-code"))
        from objectclear import ObjectClearPipeline

        pipe = ObjectClearPipeline.from_pretrained_with_custom_modules(
            str(ASSETS / "objectclear"), variant="fp16",
            torch_dtype=torch.float16, apply_attention_guided_fusion=True,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)

        def predict(image, mask, seed):
            return pipe(
                prompt="remove the instance of object", image=image, mask_image=mask,
                height=image.height, width=image.width,
                num_inference_steps=args.objectclear_steps,
                guidance_scale=args.objectclear_guidance, return_attn_map=False,
                generator=torch.Generator(device=device).manual_seed(seed),
            ).images[0]

        return predict

    if args.backend == "sdxl":
        from diffusers import StableDiffusionXLInpaintPipeline

        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            model_dir, torch_dtype=torch.float16, local_files_only=True,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)

        def predict(image, mask, seed):
            return pipe(
                prompt=prompt, image=image, mask_image=mask,
                height=image.height, width=image.width, strength=1.0,
                guidance_scale=5.0, num_inference_steps=args.steps,
                generator=torch.Generator(device=device).manual_seed(seed),
            ).images[0]

        return predict

    weights = ASSETS / "osor-phase2.pth"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    prompt_cache = ASSETS / "prompt-embeds.pt"
    if not prompt_cache.is_file():
        cache = source_module("osor_cache_prompts", UPSTREAM / "scripts" / "cache_prompts.py")
        with tempfile.TemporaryDirectory(prefix="osor-prompt-", dir=ASSETS) as directory:
            temporary = Path(directory)
            temp_embed = temporary / "embeds.pt"
            cache_config = OmegaConf.create({"model": {
                "sdxl_base": model_dir,
                "fixed_prompt": prompt,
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

    upstream = source_module("osor_inference", UPSTREAM / "scripts" / "inference_enhance.py")
    model = upstream.SDXLInferenceEnhance(
        base_model_path=model_dir, weight_path=str(weights),
        prompt_embeds_path=str(prompt_cache), lora_modules=list(config.lora.modules),
        lora_rank=config.lora.rank, model_t=config.model_t,
        device=str(device), weight_dtype=torch.bfloat16,
    )

    return osor_predictor(model, device)


def osor_predictor(model, device):
    """Use the same upstream image inference for offline and shared live weights."""
    import torch
    from torchvision.transforms.functional import to_tensor

    def predict(image, mask, seed):
        torch.manual_seed(seed)
        values, _ = model.infer(
            lq=to_tensor(image).unsqueeze(0).to(device),
            mask=to_tensor(mask).unsqueeze(0).to(device),
            return_type="pil",
        )
        return values[0]

    return predict


def load_sample(paths, resolution):
    from PIL import Image

    source, target = (Image.open(path).convert("RGB") for path in paths[:2])
    object_mask, effect_mask = (Image.open(path).convert("L") for path in paths[2:])
    if len({source.size, target.size, object_mask.size, effect_mask.size}) != 1:
        raise ValueError(f"图像与标注尺寸不一致：{paths[0]}")
    scale = min(1.0, resolution / min(source.size))
    size = tuple(max(16, math.ceil(length * scale / 16) * 16) for length in source.size)
    source, target = (image.resize(size, Image.Resampling.BICUBIC) for image in (source, target))
    object_mask, effect_mask = (
        mask.resize(size, Image.Resampling.NEAREST).point(lambda value: 255 if value >= 128 else 0)
        for mask in (object_mask, effect_mask)
    )
    return source, target, object_mask, effect_mask


def scores(output, source, target, object_mask, effect_mask, selected_mask):
    import numpy as np

    edit = np.asarray(effect_mask) > 0
    obj = np.asarray(object_mask) > 0
    given = np.asarray(selected_mask) > 0
    result, original, reference = [np.asarray(x, dtype=np.float32) / 255 for x in (output, source, target)]
    error = (result - reference) ** 2

    def psnr(region_error):
        if not region_error.size:
            return None
        return float(-10 * np.log10(max(float(region_error.mean()), 1e-12)))

    preserved = np.abs(result - original)[~(edit | obj)]
    return {
        "psnr_full": psnr(error),
        "psnr_object": psnr(error[obj]),
        "psnr_effect_only": psnr(error[edit & ~obj]),
        "psnr_effect_outside_input": psnr(error[edit & ~obj & ~given]),
        "outside_mae": float(preserved.mean()) if preserved.size else None,
        "effect_only_pixels": int((edit & ~obj).sum()),
        "effect_outside_input_pixels": int((edit & ~obj & ~given).sum()),
        "input_mask_pixels": int(given.sum()),
    }


def run(args, manifest):
    import csv
    from collections import defaultdict
    from datetime import datetime
    from statistics import fmean, median

    import torch
    from PIL import ImageFilter

    samples = list(manifest)
    random.Random(args.seed).shuffle(samples)
    samples = samples[args.offset:]
    samples = samples[:args.limit] if args.limit else samples
    if not samples:
        raise ValueError("裁取后没有可评测样本，请检查 offset 和 limit。")
    output = args.output or ROOT / "runs" / datetime.now().strftime(f"{args.backend}-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    settings = vars(args) | {"samples": samples, "output": str(output)}
    (output / "config.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
    predict = make_backend(args)
    device = torch.device(args.device)
    lpips_model = None
    if args.lpips:
        import lpips
        from torchvision.transforms.functional import to_tensor

        lpips_model = lpips.LPIPS(net="alex").to(device).eval()

    rows = []
    skips = defaultdict(int)
    with torch.inference_mode():
        for index, name in enumerate(samples):
            source, target, obj, eff = load_sample(manifest[name], args.resolution)
            kinds = {"object": obj, "effect": eff,
                     "eroded": obj.filter(ImageFilter.MinFilter(2 * args.erosion + 1))}
            warmed_up = False
            for group in dict.fromkeys(args.masks):
                mask = kinds[group]
                if mask.getbbox() is None:
                    skips[group] += 1
                    continue
                seed = args.seed + args.offset + index
                if index == 0 and not warmed_up:
                    predict(source, mask, seed)
                    torch.cuda.synchronize(device)
                    warmed_up = True
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                result = predict(source, mask, seed)
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - start
                peak_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                image_file = (output / group / name).with_suffix(".png")
                image_file.parent.mkdir(parents=True, exist_ok=True)
                result.save(image_file)
                row = {"sample": name, "mask": group, "seconds": seconds,
                       "peak_mib": peak_mib, **scores(result, source, target, obj, eff, mask)}
                if lpips_model is not None:
                    normalized = [to_tensor(x).unsqueeze(0).to(device) * 2 - 1 for x in (result, target)]
                    row["lpips_full"] = float(lpips_model(*normalized).item())
                rows.append(row)
            print(f"[{index + 1}/{len(samples)}] {name}", flush=True)
    if not rows:
        raise RuntimeError("所选样本与 mask 组合无法生成任何有效结果。")

    with (output / "per-image.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for group in dict.fromkeys(args.masks):
        group_rows = [item for item in rows if item["mask"] == group]
        report = {"images": len(group_rows), "empty_masks_skipped": skips[group]}
        for key in ("psnr_full", "psnr_object", "psnr_effect_only",
                    "psnr_effect_outside_input", "outside_mae", "lpips_full"):
            values = [row[key] for row in group_rows if row.get(key) is not None]
            report[key] = {"mean": fmean(values) if values else None, "count": len(values)}
        report["median_seconds"] = median([row["seconds"] for row in group_rows]) if group_rows else None
        report["peak_mib"] = max((row["peak_mib"] for row in group_rows), default=None)
        summary[group] = report

    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (output / "summary.json").write_text(report + "\n")
    print(report)
    print(f"结果目录：{output}")


def main():
    args = arguments()
    manifest = load_manifest()
    if not args.inspect:
        run(args, manifest)


if __name__ == "__main__":
    main()
