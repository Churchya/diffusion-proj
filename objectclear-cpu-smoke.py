#!/usr/bin/env python3
# 进入 /root/autodl-tmp/clh/code/osor
# 运行：.conda/bin/python objectclear-cpu-smoke.py
# GPU 忙时用官方权重在 CPU 上生成一组检查图片，单独保存结果。

import json
from pathlib import Path
import sys
import time

import torch

from run import load_manifest, load_sample, scores


ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "objectclear-code"), str(ROOT / ".objectclear-deps")]
from objectclear import ObjectClearPipeline


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    target_dir = ROOT / "runs/objectclear-20261210-000312/cpu-smoke"
    target_dir.mkdir(exist_ok=False)
    pipe = ObjectClearPipeline.from_pretrained_with_custom_modules(
        str(ROOT / "assets/objectclear"), torch_dtype=torch.float32, variant="fp16",
        apply_attention_guided_fusion=True,
    ).to("cpu")
    pipe.set_progress_bar_config(disable=True)
    case = "000078"
    original, target, obj, effect = load_sample(load_manifest()[case], 512)
    start = time.perf_counter()
    with torch.inference_mode():
        result = pipe(
            prompt="remove the instance of object", image=original, mask_image=obj,
            height=original.height, width=original.width,
            num_inference_steps=20, guidance_scale=1.0, return_attn_map=False,
            generator=torch.Generator(device="cpu").manual_seed(42),
        ).images[0]
    elapsed = time.perf_counter() - start
    result.save(target_dir / f"{case}.png")
    summary = {"sample": case, "backend": "ObjectClear FP32 on CPU", "seconds": elapsed,
               **scores(result, original, target, obj, effect, obj)}
    with (target_dir / "summary.json").open("x") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
