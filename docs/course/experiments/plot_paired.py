"""Generate a scientific comparison grid from raw algorithm outputs, never artwork.

Display the two previously diagnosed development frames and *both* extremes
of the signed difference against the archived result on held-out frames.
These are deliberate illustrations, not an average or an acceptance test.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from archived_clips import decode
from check_visible_background import _red
from paired_study import compare


def _font(size, bold=False):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _panel_rows(base, directory):
    selected = [("M_0008", 60, "Development: lamp"),
                ("M_0017", 60, "Development: doorway")]
    with (directory / "heldout.csv").open(encoding="utf8", newline="") as fh:
        entries = [r for r in csv.DictReader(fh) if int(r["mask_pixels"])]
    entries.sort(key=lambda r: (int(r["V2_l1"])-int(r["B_l1"]))/(3*int(r["mask_pixels"])))
    for r, label in ((entries[0], "Held-out: largest MAE drop"),
                     (entries[-1], "Held-out: largest MAE increase")):
        selected.append((r["clip"], int(r["frame"]), label))
    group = defaultdict(list)
    for rank, (clip, frame, label) in enumerate(selected):
        group[clip].append((rank, frame, label))
    result = {}
    for clip, group_rows in group.items():
        data = decode(base, int(clip[2:]))
        _, rows, predictions = compare(data, clip)
        mask = _red(data["overlay"])
        print(clip, "extracting paired panels", flush=True)
        for rank, frame, label in group_rows:
            ix = int(np.flatnonzero(data["frames"] == frame)[0])
            row = rows[ix]
            base_image = predictions["B"][0][ix]
            prototype = predictions["V2"][0][ix]
            # Development crops match the original figure. On test frames
            # center the crop on changed pixels, without reference saliency.
            if rank < 2:
                x, y = ((168, 35), (0, 10))[rank]
            else:
                yy, xx = np.where(mask[ix] & (prototype != base_image).any(axis=2))
                if not len(yy):
                    yy, xx = np.where(mask[ix])
                x = int(np.clip(np.median(xx)-72, 0, base_image.shape[1]-144))
                y = int(np.clip(np.median(yy)-87, 0, base_image.shape[0]-175))
            samples = [data["overlay"][ix], base_image, predictions["V1"][0][ix],
                       prototype, data["reference"][ix]]
            scores = [row[k+"_l1"]/(3*row["mask_pixels"]) for k in ("B", "V1", "V2")]
            crops = [im[y:y+175, x:x+144].copy() for im in samples]
            result[rank] = (dict(clip=clip, frame=frame, reason=label,
                                 xywh_after_trim=[x,y,144,175], mae_B_V1_V2=scores), crops)
        del data, predictions, samples
    return [result[k] for k in range(4)]


def draw_grid(examples, directory):
    rows = _panel_rows(examples, directory)
    w, h = 1600, 2020
    paper, ink, muted, blue, rust = "#FBFAF6", "#202D30", "#506264", "#00665C", "#9D4727"
    fig = Image.new("RGB", (w, h), paper)
    pen = ImageDraw.Draw(fig)
    def text(x, y, msg, size=24, color=ink, bold=False):
        pen.text((x, y), msg, fill=color, font=_font(size, bold))
    text(47, 18, "Visible background recovery", 42, ink, True)
    text(47, 76, "Compressed montage diagnostic   /   Estimated-mask RGB MAE (0-255; lower is better)", 24, muted)
    lefts = [47 + i*304 for i in range(5)]
    for left, name in zip(lefts, ("Input + tint", "Archive", "V1: translation", "V2: aligned", "Reference")):
        text(left, 124, name, 25, blue if name.startswith("V2") else ink, True)
    for i, (meta, images) in enumerate(rows):
        y = 164 + i*438
        pen.line((47, y, w-47, y), fill="#B9C5BE", width=2)
        clip, f = meta["clip"], meta["frame"]
        text(47, y+9, f"{clip}   /   f{f:02d}", 22, ink, True)
        text(352, y+9, meta["reason"], 22, rust if i==3 else muted)
        for left, crop in zip(lefts, images):
            fig.paste(Image.fromarray(crop.repeat(2, axis=0).repeat(2, axis=1)), (left, y+45))
        for j, val in enumerate(meta["mae_B_V1_V2"]):
            c = ink if j<2 else (blue if val < meta["mae_B_V1_V2"][0] else rust)
            text(lefts[j+1], y+397, f"{val:.2f}", 24, c, True)
    text(47, 1923, "All columns use exactly the same crop at 2x. Scores cover the full estimated mask, including fallbacks.", 22, muted)
    text(47, 1957, "Last two rows are opposite extremes among 684 held-out time points, not average outcomes.", 22, muted)
    dst = directory / "comparison.png"
    fig.save(dst)
    # Confirm every displayed source pixel against the computed arrays.
    grid = np.asarray(Image.open(dst).convert("RGB"))
    for i, (_, images) in enumerate(rows):
        start = 164 + i*438 + 45
        for left, crop in zip(lefts, images):
            np.testing.assert_array_equal(grid[start:start+350, left:left+288],
                                          crop.repeat(2, axis=0).repeat(2, axis=1))
    (directory / "comparison.json").write_text(
        json.dumps([r[0] for r in rows], indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--examples", type=Path, default=Path("examples/prove_m"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    draw_grid(args.examples, args.out)
