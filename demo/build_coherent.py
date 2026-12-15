"""Build offline plates from the *actual* PROVE-M RGB tensors, never the old MP4s.

Run from the checkout with the benchmark's data, cached uint8 baseline directory
and FFmpeg environment. No diffusion inference or GPU needed. The gallery only
accepts outputs matching all three whole-clip digests in docs/evaluation/scores.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from background_atlas import refine_atlas  # noqa: E402
from video_osor import read_mask_video, read_video_rgb  # noqa: E402


# Representative zero-based frames, selected after evaluation for illustration.
# Frame/ROI choices below never enter a score, a mask, or the model.
KEYS = {"M_0043": 60, "M_0061": 20, "M_0058": 40, "M_0076": 40, "M_0053": 60, "M_0017": 75}
ORDER = ("input", "upstream", "coherent", "mask", "internal", "gt")
MODES = ("upstream", "internal", "coherent")
OUT = ROOT / "demo/site/plates"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_clip(clip, source, cache, scores):
    files = {kind: source / kind / (clip + ".mp4") for kind in ("videos", "masks", "gts")}
    x, fps = read_video_rgb(files["videos"], short_side=512)
    mask = read_mask_video(files["masks"], (x.shape[2], x.shape[1]))
    if len(x) != 81 or fps != 16 or x.shape[:3] != mask.shape:
        raise ValueError(f"{clip}: expected 81 aligned frames at 16 fps")
    frames = {"input": x, "mask": mask}
    for mode in ("upstream", "internal"):
        frames[mode] = np.load(cache / clip / (mode + ".npy"), mmap_mode="r", allow_pickle=False)
    frames["coherent"] = refine_atlas(x, mask, frames["internal"])
    for mode in MODES:
        rgb = frames[mode]
        if rgb.shape != x.shape or rgb.dtype != np.uint8 or sha(rgb) != scores[clip, mode]["rgb_sha256"]:
            raise ValueError(f"{clip}: {mode} RGB differs from the evaluated sequence")

    gt, rate = read_video_rgb(files["gts"], short_side=512)
    if gt.shape != x.shape or rate != fps:
        raise ValueError(f"{clip}: expected a synchronized clean reference")
    frames["gt"] = gt
    return frames, {k: sha(f.read_bytes()) for k, f in files.items()}


def sheet(frames, index, size=None):
    """One tiled source; input and reference are never blended onto the predictions."""
    tiles = [frames[k][index] for k in ORDER]
    tiles[3] = np.repeat(tiles[3][:, :, None], 3, axis=2)
    if size is not None:
        tiles = [np.asarray(Image.fromarray(a).resize(size, Image.Resampling.LANCZOS)) for a in tiles]
    return np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:])))


def encode(frames, fps, path):
    _, h, w, _ = frames["input"].shape
    tw, th = (570, 320) if w > h else (320, 570)
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{3*tw}x{2*th}", "-r", str(fps), "-i", "pipe:0",
        "-an",
        "-c:v", "libvpx-vp9", "-row-mt", "1", "-threads", "3", "-cpu-used", "4",
        "-g", "8", "-crf", "24", "-b:v", "0", "-pix_fmt", "yuv420p", str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(81):
            proc.stdin.write(sheet(frames, i, (tw, th)))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"FFmpeg failed for {path}")
    return [tw, th]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PROVE-M directory containing videos, masks, gts")
    parser.add_argument("cache", type=Path, help="rgb directory containing M_####/{upstream,internal}.npy")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (ROOT / "docs/evaluation/scores.csv").open(encoding="utf-8") as f:
        scores = {(r["clip"], r["mode"]): r for r in csv.DictReader(f)}
    manifest = {"grid": [3, 2], "order": ORDER, "fps": 16, "frames": 81, "clips": {}}
    for clip, key in KEYS.items():
        frames, sources = read_clip(clip, args.source, args.cache, scores)
        poster = args.output / (clip + ".webp")
        movie = args.output / (clip + ".webm")
        pixels = sheet(frames, key)
        Image.fromarray(pixels).save(poster, lossless=True, method=4)
        with Image.open(poster) as im:
            if not np.array_equal(pixels, np.asarray(im)):
                raise ValueError(f"{clip}: keyframe does not match the source")
        tile = encode(frames, 16, movie)
        _, h, w, _ = frames["input"].shape
        manifest["clips"][clip] = {
            "keyframe": key, "tile": [w, h], "video_tile": tile,
            "masked_mae": {k: float(scores[clip, k]["masked_mae"]) for k in MODES},
            "rgb_sha256": {k: scores[clip, k]["rgb_sha256"] for k in MODES},
            "source_sha256": sources,
            "file_sha256": {p.name: sha(p.read_bytes()) for p in (poster, movie)},
        }
        print(f"{clip}: verified both baselines, final RGB and lossless frame {key}", flush=True)
    (args.output / "catalog.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
