#!/usr/bin/env python3
# 进入 /root/autodl-tmp/clh/code/osor
# 运行：.conda/bin/python report.py runs/full-20261209-225331
# 对齐三种 mask 的逐图数据，计算配对差异并生成可视化检查图。

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from run import MASK_GROUPS, load_manifest, load_sample, scores


def read_runs(roots):
    rows = {}
    for root in roots:
        with (root / "per-image.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["sample"], row["mask"]
                if key in rows:
                    raise ValueError(f"重复样本：{key}")
                image = (root / row["mask"] / row["sample"]).with_suffix(".png")
                if not image.is_file():
                    raise FileNotFoundError(image)
                rows[key] = (row, image)
    return rows


def pairing(baseline, osor, keys, metric):
    triples = [(key, float(baseline[key][0][metric]), float(osor[key][0][metric]))
               for key in keys if baseline[key][0][metric] and osor[key][0][metric]]
    return triples


def difference(values, rng):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("没有可配对的有效分数。")
    draws = rng.integers(0, array.size, size=(5000, array.size))
    interval = np.quantile(array[draws].mean(axis=1), (0.025, 0.975))
    return {"count": int(array.size), "mean": float(array.mean()),
            "ci95": interval.tolist(), "positive_fraction": float((array > 0).mean())}


def as_record(triples, rng):
    return {
        "sdxl": float(np.mean([item[1] for item in triples])),
        "osor": float(np.mean([item[2] for item in triples])),
        "osor_minus_sdxl": difference([item[2] - item[1] for item in triples], rng),
    }


def composite_baseline(cases, baseline, osor, rng):
    """把普通 SDXL 的 mask 外像素还原为原图，评估只编辑指定区域的对照。"""
    metrics = ("psnr_full", "psnr_effect_only", "outside_mae")
    pairs = {group: {metric: [] for metric in metrics} for group in MASK_GROUPS}
    for sample, paths in cases.items():
        original, target, obj, effect = load_sample(paths, 512)
        masks = {"object": obj, "effect": effect,
                 "eroded": obj.filter(ImageFilter.MinFilter(9))}
        for group, mask in masks.items():
            key = sample, group
            if key not in baseline:
                continue
            with Image.open(baseline[key][1]) as prediction:
                composite = Image.composite(prediction.convert("RGB"), original, mask)
            values = scores(composite, original, target, obj, effect, mask)
            for metric in metrics:
                if values[metric] is not None and osor[key][0][metric]:
                    pairs[group][metric].append((key, values[metric], float(osor[key][0][metric])))
    return {group: {metric: as_record(triples, rng) for metric, triples in data.items()}
            for group, data in pairs.items()}


def inspect_images(path, cases, baseline, osor, primary):
    ordered = sorted(primary, key=lambda item: item[2] - item[1])
    chosen = [
        ("Largest SDXL advantage", ordered[0]),
        ("Median difference", ordered[len(ordered) // 2]),
        ("Largest OSOR advantage", ordered[-1]),
    ]
    box_width, box_height, caption_height = 235, 188, 24
    sheet = Image.new("RGB", (box_width * 5, (box_height + caption_height) * len(chosen)), "#141b24")
    drawer = ImageDraw.Draw(sheet)
    for row_index, (reason, (key, sdxl_metric, osor_metric)) in enumerate(chosen):
        sample, _ = key
        original, reference, mask, effect = cases[sample]
        columns = [
            (original, f"{sample} | {reason}"),
            (mask, "Object-only input mask"),
            (baseline[key][1], f"SDXL | effect PSNR {sdxl_metric:.1f} dB"),
            (osor[key][1], f"OSOR | effect PSNR {osor_metric:.1f} dB"),
            (reference, "Reference background"),
        ]
        y = row_index * (box_height + caption_height)
        for index, (image_path, caption) in enumerate(columns):
            x = index * box_width
            with Image.open(image_path) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (box_width - 8, box_height - 8))
            drawer.text((x + 5, y + 5), caption, fill="#e8effc")
            sheet.paste(thumb, (x + (box_width - thumb.width) // 2, y + caption_height))
    with path.open("xb") as stream:
        sheet.save(stream, "JPEG", quality=88)


def main():
    parser = argparse.ArgumentParser(description="生成完整评测的配对汇总")
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    root = args.result
    baseline = read_runs([root / "sdxl-a", root / "sdxl-b"])
    osor = read_runs([root / "osor"])
    expected = load_manifest()
    if baseline.keys() != osor.keys():
        raise ValueError("两种方法的样本或 mask 条件不一致。")
    if {sample for sample, group in baseline if group == "object"} != expected.keys():
        raise ValueError("物体 mask 条件没有覆盖全部完整配对样本。")
    keys = sorted(baseline)
    rng = np.random.default_rng(42)
    table = {}
    for group in MASK_GROUPS:
        group_keys = [key for key in keys if key[1] == group]
        table[group] = {
            "images_per_method": len(group_keys),
            **{metric: as_record(pairing(baseline, osor, group_keys, metric), rng)
               for metric in ("psnr_full", "psnr_object", "psnr_effect_only", "outside_mae")},
            "median_seconds": {
                "sdxl": median(float(baseline[key][0]["seconds"]) for key in group_keys),
                "osor": median(float(osor[key][0]["seconds"]) for key in group_keys),
            },
            "peak_mib": {
                "sdxl": max(float(baseline[key][0]["peak_mib"]) for key in group_keys),
                "osor": max(float(osor[key][0]["peak_mib"]) for key in group_keys),
            },
        }

    primary = pairing(baseline, osor, [key for key in keys if key[1] == "object"], "psnr_effect_only")
    full = pairing(baseline, osor, [key for key in keys if key[1] == "effect"], "psnr_effect_only")
    primary_map = {key[0]: (a, b) for key, a, b in primary}
    full_map = {key[0]: (a, b) for key, a, b in full}
    sample_ids = sorted(primary_map.keys() & full_map.keys())
    baseline_drop = [full_map[name][0] - primary_map[name][0] for name in sample_ids]
    osor_drop = [full_map[name][1] - primary_map[name][1] for name in sample_ids]
    paired_drop = np.asarray(baseline_drop) - np.asarray(osor_drop)
    report = {
        "total_images_per_method": len(keys),
        "metrics": table,
        "metrics_with_hard_composite_sdxl": composite_baseline(expected, baseline, osor, rng),
        "effect_psnr_drop_using_object_only": {
            "sdxl": float(np.mean(baseline_drop)),
            "osor": float(np.mean(osor_drop)),
            "sdxl_drop_minus_osor_drop": difference(paired_drop, rng),
        },
    }
    with (root / "comparison.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    inspect_images(root / "examples.jpg", expected, baseline, osor, primary)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
