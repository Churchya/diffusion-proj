"""Audit the two f60 illustrations from the five-frame PNG pilot, not MP4s."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from check_visible_background import _preview, _red, _score
from visible_background import recover_visible_background


def check(examples):
    fig = Path(__file__).with_name("Video-OSOR-prototype-diagnostic.png")
    grid = np.asarray(Image.open(fig).convert("RGB"))
    output = {}
    for name, x, y, top in (("M_0008", 168, 68, 301), ("M_0017", 0, 43, 926)):
        path = examples / (name + "_filmstrip.png")
        panels = _preview(np.asarray(Image.open(path).convert("RGB")))
        overlay, current = panels[0].copy(), panels[3].copy()
        mask = _red(overlay)
        recovered, used = recover_visible_background(overlay, mask, current)
        gt = panels[4]  # only for scoring and comparing to the printed reference
        row = _score(current[3], recovered[3], gt[3], mask[3], used[3])
        row["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        row["crop_xywh_before_label_trim"] = [x, y, 144, 175]
        for left, src in zip((60, 516, 972, 1428), (overlay, current, recovered, gt)):
            excerpt = src[3, y-33:y-33+175, x:x+144]
            printed = grid[top:top+525, left:left+432]
            np.testing.assert_array_equal(printed, excerpt.repeat(3, axis=0).repeat(3, axis=1))
        row["all_4_crops_verified"] = True
        output[name] = row
    return dict(
        warning="PNG strip frame 60 only. RGB MAE over the full estimated mask, not the crop.",
        panel_sha256=hashlib.sha256(fig.read_bytes()).hexdigest(),
        results=output,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    print(json.dumps(check(parser.parse_args().examples), indent=2))
