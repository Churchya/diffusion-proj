#!/usr/bin/env python3
# 进入 /root/autodl-tmp/clh/code/osor
# 运行：.conda/bin/python report-objectclear.py runs/full-20261209-225331 runs/objectclear-当前时间/full
# 对照普通 SDXL、ObjectClear 和 OSOR，生成配对指标、逐图表和可视化例子。

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from report import MASK_GROUPS, difference, load_manifest, pairing, read_runs


def compare_images(output, cases, methods, evaluation):
    ordered = sorted(evaluation, key=lambda row: row[2] - row[1])
    examples = [
        ("ObjectClear advantage", ordered[0]),
        ("Median difference", ordered[len(ordered) // 2]),
        ("OSOR advantage", ordered[-1]),
    ]
    columns = ("Input", "Input mask", "SDXL", "ObjectClear", "OSOR", "Reference")
    width, height, caption = 206, 164, 24
    sheet = Image.new("RGB", (width * len(columns), (height + caption) * len(examples)), "#141b24")
    draw = ImageDraw.Draw(sheet)
    for index, (note, (key, _, _)) in enumerate(examples):
        sample, _ = key
        original, reference, mask, _ = cases[sample]
        images = (original, mask, *(predictions[key][1] for predictions in methods.values()), reference)
        top = index * (height + caption)
        for column, (label, path) in enumerate(zip(columns, images)):
            left = column * width
            label = f"{sample} | {note}" if column == 0 else label
            draw.text((left + 4, top + 5), label, fill="#e8effc")
            with Image.open(path) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (width - 8, height - 8))
            sheet.paste(thumb, (left + (width - thumb.width) // 2, top + caption))
    with output.open("xb") as stream:
        sheet.save(stream, "JPEG", quality=88)


def report(previous, new, shards):
    cases = load_manifest()
    methods = {
        "sdxl": read_runs([previous / "sdxl-a", previous / "sdxl-b"]),
        "objectclear": read_runs(shards or [new]),
        "osor": read_runs([previous / "osor"]),
    }
    objectclear, osor = methods["objectclear"], methods["osor"]
    keys = sorted(objectclear)
    if any(set(keys) != predictions.keys() for predictions in methods.values()):
        raise ValueError("三个方法必须覆盖同一组图像和 mask。")
    if {key[0] for key in keys if key[1] == "object"} != cases.keys():
        raise ValueError("物体 mask 条件未覆盖全部 CORNE-Val 完整配对。")

    rng = np.random.default_rng(42)
    table = {}
    metric_names = ("psnr_full", "psnr_object", "psnr_effect_only", "outside_mae")
    for group in MASK_GROUPS:
        group_keys = [key for key in keys if key[1] == group]
        group_result = {
            "images_per_method": len(group_keys),
            "median_seconds": {
                name: median(float(rows[key][0]["seconds"]) for key in group_keys)
                for name, rows in methods.items()
            },
        }
        for metric in metric_names:
            metric_keys = [key for key in group_keys if all(rows[key][0][metric] for rows in methods.values())]
            group_result[metric] = {
                name: float(np.mean([float(rows[key][0][metric]) for key in metric_keys]))
                for name, rows in methods.items()
            }
            group_result[metric]["osor_minus_objectclear"] = difference(
                [float(osor[key][0][metric]) - float(objectclear[key][0][metric]) for key in metric_keys], rng,
            )
        table[group] = group_result

    report_data = {"images_per_method": len(keys), "mask_conditions": table}
    with (new / "comparison3.json").open("x") as file:
        json.dump(report_data, file, indent=2)
        file.write("\n")
    with (new / "three-methods.csv").open("x", newline="") as file:
        output = csv.writer(file)
        output.writerow(["sample", "mask", "model", *metric_names, "seconds"])
        for key in keys:
            for name, rows in methods.items():
                output.writerow([*key, name, *(rows[key][0][metric] for metric in metric_names), rows[key][0]["seconds"]])
    comparison = pairing(objectclear, osor, [key for key in keys if key[1] == "object"], "psnr_effect_only")
    compare_images(new / "comparison3.jpg", cases, methods, comparison)
    print(json.dumps(report_data, indent=2))


def main():
    parser = argparse.ArgumentParser(description="汇总 ObjectClear 与现有两种方法的对照")
    parser.add_argument("previous", type=Path)
    parser.add_argument("objectclear", type=Path)
    parser.add_argument("--shards", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    report(args.previous, args.objectclear, args.shards)


if __name__ == "__main__":
    main()
