"""Extract the four M_0006 contact sheets used by the synchronized replay.

Display only. Never use these sheets as candidate input: each includes a
reference view. Source files are local and pinned. Offsets are *after*
the 33-pixel title trim. All panels of a sheet use exactly the same crop.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

import numpy as np
from PIL import Image

DEMO = Path(__file__).resolve().parent
SRC = DEMO.parent / "examples" / "prove_m"
EXPERIMENTS = DEMO.parent / "docs" / "course" / "experiments"
sys.path.insert(0, str(EXPERIMENTS))
import archived_clips as archive  # noqa: E402

# Each tuple: first frame, x, y, square side. No colour correction or resizing.
WINDOWS = {"seat": (61, 186, 91, 128), "sign": (64, 204, 13, 128), "wall": (61, 372, 17, 80)}
STRIP_SHA256 = "f5576324ac71625c35b85cca5585cbebac7b4c9f8b6d1190de34dcf8a701443e"


def frames():
    file = SRC / "M_0006_compare.mp4"
    buf = file.read_bytes()
    oid = hashlib.sha1(b"blob " + str(len(buf)).encode() + b"\0" + buf).hexdigest()
    if oid != archive.CLIPS[6] or archive.grid_shape(6, buf) != (512, 1368) or archive.TRIM != 33:
        raise ValueError("M_0006 source or display geometry has changed")
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(file),
               "-map", "0:v:0", "-frames:v", "82", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    else:
        wasm = Path(sysconfig.get_path("purelib")) / "gradio/templates/frontend/static/ffmpeg"
        if not (wasm / "ffmpeg-core.wasm").exists() or not shutil.which("node"):
            raise RuntimeError("Install FFmpeg, or use Node and Gradio's bundled FFmpeg")
        cmd = ["node", "--no-warnings", str(EXPERIMENTS / "decode_yuv.mjs"),
               str(wasm), str(file), "1368", "512"]
    payload = subprocess.check_output(cmd, timeout=90)
    yuv = np.frombuffer(payload, np.uint8).reshape(81, 1368 * 512 * 3 // 2)
    # Input, vanilla, PixelFlow, Video-OSOR, clean reference.
    offsets = [(0, 0), (456, 0), (912, 0), (456, 256), (912, 256)]
    return [archive._to_rgb(yuv, x, y, range(61, 80), (512, 1368)) for x, y in offsets]


def sheets():
    panels = frames()
    for name, (first, x, y, size) in WINDOWS.items():
        i = first - 61
        crops = [a[i:i+16, y:y+size, x:x+size] for a in panels]
        yield name, np.concatenate(crops, axis=2).reshape(16 * size, 5 * size, 3)
    # The five PNG-only times were intentionally excluded from the replay study.
    file = SRC / "M_0006_filmstrip.png"
    if hashlib.sha256(file.read_bytes()).hexdigest() != STRIP_SHA256:
        raise ValueError("Unexpected M_0006 still montage")
    with Image.open(file) as strip:
        if strip.size != (2280, 1280):
            raise ValueError("Unexpected M_0006 still size")
        rgb = np.asarray(strip.convert("RGB"))
    yield "scene", np.concatenate(rgb.reshape(5, 256, 5, 456, 3)[:, 33:, 3], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify pixel equivalence")
    args = parser.parse_args()
    for key, pixels in sheets():
        path = DEMO / "site" / "img" / f"m6-{key}.png"
        if not args.check:
            Image.fromarray(pixels).save(path)
        with Image.open(path) as result:
            if result.mode != "RGB" or not np.array_equal(np.asarray(result), pixels):
                raise ValueError(f"Wrong pixels in {path.name}")
            print(f"{path.name}: {result.width} x {result.height}, {path.stat().st_size:,} bytes, RGB exact")


if __name__ == "__main__":
    main()
