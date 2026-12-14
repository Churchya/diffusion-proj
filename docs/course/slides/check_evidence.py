"""Check numeric claims against the archived tables, RGB crop and held-out experiment.

Uses only the standard library and Pillow. Does not execute a model or modify
slides. The checks follow the formatting conventions of this Beamer source.
"""
import json
import re
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "examples"
TEX = (HERE / "main.tex").read_text(encoding="utf-8-sig")


def check(condition, label):
    if not condition:
        raise ValueError(label)


def load(filename):
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def match_table(cmd, expected):
    found = [re.findall(r"\{([^{}]*)\}", row)[3:]
             for row in TEX.splitlines() if row.startswith("\\" + cmd + "{")]
    check(found == expected, f"Wrong {cmd} data or order. Expected {expected}, saw {found}")


def check_images():
    metrics = load("corne_comparison4.json")["mask_conditions"]["object"]
    check(metrics["images_per_method"] == 218, "CORNE-Val sample count")
    rows = []
    for method in ["sdxl", "objectclear", "osor", "osor_alpha"]:
        rows.append([format(metrics[k][method], fmt) for k, fmt in (
            ("psnr_full", ".2f"), ("psnr_object", ".2f"),
            ("outside_mae", ".5f"), ("median_seconds", ".2f"))])
    match_table("imrow", rows)
    for metric in ("psnr_full", "psnr_object"):
        change = metrics[metric]["osor_alpha"] - metrics[metric]["osor"]
        check(f"{change:.2f}\\,dB" in TEX, f"CORNE-Val change: {metric}")
    mae = metrics["outside_mae"]
    check("1/" + str(round(mae["osor"] / mae["osor_alpha"])) in TEX, "MAE reduction")
    print("p4: 218 paired images; four methods and headline changes match.")


def check_video():
    summary = load("prove_m_summary.json")
    rows = []
    for method in ["vanilla", "mod1_alpha", "pixel_flow", "ours"]:
        m = summary[method]
        check(m["videos"] == 80, f"PROVE-M: {method}")
        for k in ("warp_err_edit", "outside_mae", "tlpips"):
            check(m[k]["count"] == 80, f"PROVE-M: {method}/{k}")
        width = f'{1000 * m["warp_err_edit"]["mean"]:.2f}'
        rows.append([width, width, f'{m["outside_mae"]["median"]:.5f}',
                     f'{m["tlpips"]["mean"]:.5f}'])
    match_table("vidrow", rows)
    ratio = summary["ours"]["warp_err_edit"]["mean"] / summary["vanilla"]["warp_err_edit"]["mean"]
    check(f"{100*(1-ratio):.1f}\\%" in TEX, "Relative warp error reduction")
    print("p6: 80 archived videos; means, medians and chart labels match.")


def check_crop():
    with Image.open(DATA / "prove_m" / "M_0017_advantage_preview.png") as img:
        check(img.size == (2280, 512), "Unexpected M_0017 sheet dimensions")
        cells = [img.crop((x+393, 145, x+450, 179)).convert("RGB") for x in range(0, 2280, 456)]
    errors = []
    for crop in cells[1:4]:
        diff = ImageChops.difference(crop, cells[4])
        errors.append(f"{sum(ImageStat.Stat(diff).mean) / 3:.2f}")
    page = TEX.split("% 07 /", 1)[1].split("% 08 /", 1)[0]
    found = re.findall(r"^\\txtr.*\{(\d+\.\d+)\}$", page, re.M)
    check(found == errors, f"Expected M_0017 crop scores {errors}, saw {found}")
    print(f"p7: RGB crop MAE on scale 0 to 255: {', '.join(errors)}.")


def check_heldout(paired=HERE.parent / "experiments" / "paired"):
    page = (HERE / "closing.tex").read_text(encoding="utf-8-sig")
    held = json.loads((paired / "heldout.json").read_text(encoding="utf-8"))
    clips = held["records"]
    check(held["split"] == "heldout" and len(clips) == 9, "Held-out split")
    check(sum(c["frames"] for c in clips) == 684 and sum(c["scored"] for c in clips) == 661,
          "Proxy evaluation coverage")
    before, after = (sum(c[mode]["mae"] for c in clips) / len(clips) for mode in ("B", "V2"))
    gain = 100 * (1 - after / before)
    passed = sum(c["V2"]["mae"] <= 0.99 * c["B"]["mae"] for c in clips)
    check(gain < 5 and passed < 5 and not held["evaluation"]["passed"], "Held-out outcome")
    garage = next(c for c in clips if c["clip"] == "M_0038")
    for number in [before, after, garage["B"]["mae"], garage["V2"]["mae"]]:
        check(f"{number:.2f}" in page, f"Missing held-out MAE: {number}")
    check(f"{gain:.2f}\\%" in page and f"{{{passed} 段}}" in page, "Held-out gates")
    print(f"p9: held-out MAE change {gain:.2f}% lower; {passed}/9 improved at least 1%.")
    door_file = paired / "door.json"
    door = json.loads(door_file.read_text(encoding="utf-8"))
    check(door["clip"] == "M_0017" and door["frame"] == 60, "Wrong development example")
    offsets = [(rec["V1_median_absolute_px"], rec["V2_median_absolute_px"])
               for rec in door["donors"]]
    check(offsets == [(3, 0)] * 5, "Door edge diagnostic")
    check("5 个候选帧" in page and "3 像素降至 0" in page, "Door labels")
    crops = json.loads((paired / "comparison.json").read_text(encoding="utf-8"))
    check(crops[1]["clip"] == "M_0017" and crops[1]["frame"] == 60, "Wrong crop row")
    with Image.open(paired / "comparison.png") as panel:
        check(panel.size == (1600, 2020), "Unexpected paired montage size")
    print("p9: checked doorway montage, all five development-frame edge medians 3 to 0 px.")


if __name__ == "__main__":
    check_images()
    check_video()
    check_crop()
    check_heldout()
