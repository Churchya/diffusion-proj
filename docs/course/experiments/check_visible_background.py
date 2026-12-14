"""Diagnostic only: use repository preview strips as a low-res input proxy.

This is not a PROVE-M result. The inputs are compressed / resized and the
masks below are estimates from a red overlay; real red objects may be included.
GT is used only to score, after retrieval has completed. No GT data or error
maps are passed to the algorithm. Compare the same pixels, fallback included.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from visible_background import recover_visible_background


def _preview(data):
    # Rows: red overlay, vanilla, PixelFlow, Video-OSOR, GT. Remove all labels.
    h, w = data.shape[0] // 5, data.shape[1] // 5
    if data.shape[:2] != (5 * h, 5 * w):
        raise ValueError("unexpected filmstrip size")
    return data.reshape(5, h, 5, w, 3).transpose(0, 2, 1, 3, 4)[:, :, 33:].copy()


def _red(rgb):
    r, g, b = rgb.astype(np.int16).transpose(3, 0, 1, 2)
    return (r > 102) & ((r - g) > 64) & ((r - b) > 64)


def _score(old, new, gt, mask, used):
    def mae(a):
        return round(float(np.abs(a[mask].astype(float) - gt[mask]).mean()), 4) if mask.any() else None
    return dict(estimated_mask_px=int(mask.sum()), returned_px=int(used[mask].sum()),
                original_mae_255=mae(old), retrieval_mae_255=mae(new))


def inspect(path):
    data = _preview(np.array(Image.open(path).convert("RGB")))
    src, old = data[0].copy(), data[3].copy()
    mask = _red(src)
    new, used = recover_visible_background(src, mask, old)
    assert np.array_equal(old[~mask], new[~mask])
    gt = data[4]
    result = _score(old, new, gt, mask, used)
    if path.stem == "M_0008_filmstrip":
        # Preselected partial car-head region; not used by the reconstruction.
        region = np.zeros_like(mask)
        region[3, 123-33:201-33, 213:266] = True
        result["posthoc_car_f60"] = _score(old, new, gt, mask & region, used)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path(__file__).resolve().parent / "examples" / "prove_m")
    args = parser.parse_args()
    files = sorted(args.examples.glob("M_*_filmstrip.png"))
    if not files:
        raise SystemExit("No comparison strips found")
    print(json.dumps(dict(
        warning="Five-frame thumbnail proxy only; estimated masks; not full PROVE-M.",
        results={f.stem: inspect(f) for f in files}
    ), indent=2))
