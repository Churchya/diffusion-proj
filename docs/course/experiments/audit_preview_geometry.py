"""Read-only geometry audit, independent of scoring and inference.

This script compares archived MP4 crops with the five PNG preview frames.
No PNG pixels or decoded preview frames are passed to the methods.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import archived_clips as ac
from check_visible_background import _preview


def main(base):
    rows = []
    # The MP4 grid contains one extra method (Alpha Comp), between PixelFlow
    # and Video-OSOR, not present on the PNG filmstrip.
    for cid in ac.CLIPS:
        tag = f"M_{cid:04d}"
        with Image.open(base / f"{tag}_filmstrip.png") as sheet:
            preview = _preview(np.asarray(sheet.convert("RGB")))
        extra = {}
        convert = ac._to_rgb
        def audit(yuv, left, top, sample, shape):
            # Replace the sample only inside this independent cross-check.
            extra["shape"] = list(shape)
            return convert(yuv, left, top, np.arange(0, 81, 20), shape)
        with patch.object(ac, "_to_rgb", audit):
            data = ac.decode(base, cid)
        keys = ("overlay", "baseline", "reference")
        for field, idx in zip(keys, (0, 3, 4)):
            if data[field].shape != preview[idx].shape:
                raise AssertionError(f"MP4/PNG shape mismatch: {tag}/{field}")
        stats = dict(clip=tag, grid_hw=extra["shape"], trimmed_hw=list(preview.shape[2:4]),
                     mp4_yuv_sha256=data["yuv_sha256"], mae={}, horizontal_flip_mae={})
        for field, idx in zip(keys, (0, 3, 4)):
            delta = data[field].astype(np.int16)-preview[idx]
            scores = np.abs(delta).mean(axis=(1,2,3))
            flip = data[field].astype(np.int16)-preview[idx,:,:,::-1]
            stats["mae"][field] = list(map(float, scores))
            stats["horizontal_flip_mae"][field] = float(np.abs(flip).mean())
            if (np.any(scores >= 12) or np.abs(delta).mean() >= np.abs(flip).mean()):
                raise AssertionError(f"MP4/PNG geometry mismatch: {tag}/{field}")
        rows.append(stats)
    return dict(scope="MP4 vs approved PNG geometry QA only, not a method score.",
                mapping="MP4 tiles 0/4/5 vs PNG rows 0/3/4; remove top 33 rows.",
                frames=[0, 20, 40, 60, 80], records=rows)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--examples", type=Path, default=Path("examples/prove_m"))
    print(json.dumps(main(cli.parse_args().examples), indent=2, allow_nan=False))
