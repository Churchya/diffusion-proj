"""Rebuild the typeset tables and independently check report evidence (no model calls)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image

from paired_audit import paired_macros

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = HERE.parent / "experiments"
EXAMPLES = ROOT / "examples"


def check(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def data():
    masks = {"object": "物体", "effect": "含效应", "eroded": "腐蚀"}
    models = {"sdxl": "SDXL", "objectclear": "ObjectClear", "osor": "OSOR", "osor_alpha": "OSOR + Alpha"}
    modes = {"vanilla": "逐帧 OSOR", "pixel_flow": "PixelFlow", "mod1_alpha": "逐帧 + Alpha", "ours": "Video-OSOR"}
    # A report number belongs to one specific archived experiment, not all future reruns.
    for name, digest in (
        ("corne_comparison4.json", "2c9e3daddd915263461a571e54feb931916b64f8b9544a4bcf59df1f2ba0b46b"),
        ("prove_m_summary.json", "3addc8b5fb8ccba8e17e64c4a0ae6aaed3e50be3ca58c92386461a7871ba96ce"),
    ):
        blob = (EXAMPLES / name).read_text(encoding="utf-8").encode()
        check(hashlib.sha256(blob).hexdigest() == digest, f"{name} changed; review all claims before updating")
    corne = read(EXAMPLES / "corne_comparison4.json")["mask_conditions"]
    videos = read(EXAMPLES / "prove_m_summary.json")
    fields = defaultdict(set)
    with (ROOT / "assets" / "corne.tsv").open(encoding="utf-8") as f:
        for record in csv.reader(f, delimiter="\t"):
            path = Path(record[1])
            if path.parent.name in {"bg", "shot", "mask_sam", "mask_eff"}:
                fields[path.parent.name].add(path.stem)
    check(len(fields) == 4 and len(set.intersection(*fields.values())) == 218, "Incomplete CORNE pairs")
    check(set.union(*fields.values()) - fields["shot"] == {"000111"}, "Unexpected missing input ID")
    macros = {}
    img = []
    for m, label in masks.items():
        condition = corne[m]
        check(condition["images_per_method"] == 218, m)
        if img:
            img.append(r"\midrule")
        for k, name in models.items():
            img.append(row(label if k == "sdxl" else "", name,
                           *(f"{condition[q][k]:.2f}" for q in ("psnr_full", "psnr_object", "psnr_effect_only")),
                           f"{condition['outside_mae'][k]:.5f}", f"{condition['median_seconds'][k]:.2f}"))
    macros["ImageRows"] = "\n".join(img)
    for k, name in modes.items():
        check(videos[k]["videos"] == 80 and
              all(v["count"] == 80 for v in videos[k].values() if isinstance(v, dict)), name)
    spatial, temporal = [], []
    for k, name in modes.items():
        d = videos[k]
        spatial.append(row(name, *(f"{d[q]['mean']:.2f}" for q in ("psnr_full", "psnr_mask", "psnr_halo")),
                           f"{d['lpips_full']['mean']:.4f}",
                           *(f"{d['outside_mae'][s]:.5f}" for s in ("mean", "median"))))
        temporal.append(row(name, *(f"{d[q]['mean']:.5f}" for q in ("warp_err_full", "warp_err_edit", "tlpips")),
                            f"{d['fps']['mean']:.2f}"))
    macros["VideoSpatialRows"] = "\n".join(spatial)
    macros["VideoTemporalRows"] = "\n".join(temporal)
    paired = videos["paired_deltas"]
    wins = []
    for field, label in (("outside_mae", "外区改动"), ("psnr_full", "全图 PSNR"), ("warp_err_edit", "编辑区对齐误差"),
                         ("lpips_full", "全图 LPIPS"), ("tlpips", "全图 tLPIPS")):
        bars = []
        for k in ("vanilla", "pixel_flow", "mod1_alpha"):
            d = paired["ours_minus_" + k]
            check(d["videos"] == 80 and math.isclose(d[field]["mean"],
                  videos["ours"][field]["mean"] - videos[k][field]["mean"], abs_tol=1e-8), k + "/" + field)
            n = d[field]["better_fraction"] * d["videos"]
            check(abs(n - round(n)) < 1e-6, "Invalid win count")
            bars.append(r"\pairbar{%d}" % round(n))
        wins.append(row(label, *bars))
    macros["WinRows"] = "\n".join(wins)
    a = corne["object"]
    macros["ImageGain"] = f"{a['psnr_full']['osor_alpha'] - a['psnr_full']['osor']:.2f}"
    macros["ImageRatio"] = f"{a['outside_mae']['osor'] / a['outside_mae']['osor_alpha']:.1f}"
    for k, label in (("vanilla", "Vanilla"), ("pixel_flow", "Flow"), ("mod1_alpha", "Alpha")):
        r = videos["ours"]["warp_err_edit"]["mean"] / videos[k]["warp_err_edit"]["mean"]
        decimals = 2 if label == "Flow" else 1
        macros["WarpVs" + label] = f"{100 * (1-r):.{decimals}f}" + r"\%"
    # RGB 8-bit, fixed rectangular ROI in each 456 x 256 upper panel, y includes label.
    with Image.open(EXAMPLES / "prove_m" / "M_0017_advantage_preview.png") as src:
        check(src.size == (2280, 512) and src.mode == "RGB", "Unexpected corridor contact sheet")
        pixels = src.load()
        for i, label in enumerate(("Input", "OSOR", "Flow", "Video")):
            err = sum(abs(pixels[x+456*i, y][c] - pixels[x+456*4, y][c])
                      for y in range(145, 179) for x in range(393, 450) for c in range(3))
            macros["Sign" + label] = f"{err/(34*57*3):.2f}"

    directory = EXP / "paired"
    for name, digest in (
        ("comparison.png", "0b5f7f6f77395bf8508cd8405610f9c140dd0e1cae67c3533957f7d18bcb3f63"),
        ("heldout.json", "15720f750b1a229e74aa1342204fc451986dbf7329ae6a0110dde675789afcfb"),
    ):
        path = directory / name
        data_bytes = path.read_bytes() if name.endswith(".png") else path.read_text(encoding="utf-8").encode()
        check(hashlib.sha256(data_bytes).hexdigest() == digest, f"Frozen {name} changed; review claims")
    macros.update(paired_macros(directory))
    return "% Generated by verify.py from archived evidence; do not hand-edit.\n" + "".join(
        "\\newcommand{\\" + key + "}{" + value + "}\n" for key, value in macros.items())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Regenerate archive_numbers.tex after checking the sources.")
    args = cli.parse_args()
    content = data()
    target = HERE / "archive_numbers.tex"
    if args.write:
        with target.open("w", encoding="utf-8", newline="\n") as f:
            f.write(content)
    check(content == target.read_text(encoding="utf-8"), "Stale archive_numbers.tex; inspect the archives")
    print("Verified: 218 pairs x 3 masks, 80 videos x 4 variants, paired wins, exit-sign ROI, two development clips, and 684 held-out times.")
