"""Deterministic decode of the eleven archived montages. No inference here."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sysconfig

import numpy as np


# Exact archived comparison blobs in the aa291785 tree.
CLIPS = {
    1: "eabb735783c363c05a82f2c3f2a813f172121608",
    2: "cd4b46f0c9e80fd93f5a3260656c34004fb29615",
    3: "e528021603f1bf73958ba90ad14b59d5d84c871a",
    4: "f42c9cab90d0809795e81acc96abe1d7309824cb",
    5: "e6b84b40f22ccd1984f28ec0fc6026d0845fd08b",
    6: "95fa5c9e0401b4af8509abd937a766e31bb29264",
    7: "6ba54b7374bcca42c0c1d781a7231e1335c8e445",
    8: "726306ab3ea1c03247777b3b1574cc7cd8ecee24",
    13: "fe581baf6a05ba5745707f32af02a9768a5ec64e",
    17: "c60e93fb29b541e6592a3e62e9d9496ab4be25b1",
    38: "810cea6d1775e8a15227a3ee8f2c373310b9c6fc",
}
DEV = (8, 17)
TEST = tuple(k for k in CLIPS if k not in DEV)
FRAMES, H, W = 81, 512, 1368


def _to_rgb(yuv, left, top, sample):
    """BT.601 limited range, fixed integer rounding, nearest 4:2:0 chroma."""
    split = H * W
    raw_y = yuv[:, :split].reshape(FRAMES, H, W)
    raw_uv = yuv[:, split:].reshape(FRAMES, 2, H // 2, W // 2)
    rgb = np.empty((len(sample), 223, 456, 3), dtype=np.uint8)
    for j, i in enumerate(sample):
        luma = raw_y[i, top:top + 256, left:left + 456].astype(np.int32) - 16
        cb, cr = raw_uv[i, :, top//2:top//2 + 128, left//2:left//2 + 228].astype(np.int32) - 128
        cb = cb.repeat(2, axis=0).repeat(2, axis=1)
        cr = cr.repeat(2, axis=0).repeat(2, axis=1)
        offset = 298 * luma + 128
        for k, value in enumerate((offset + 409 * cr,
                                   offset - 100 * cb - 208 * cr,
                                   offset + 516 * cb)):
            rgb[j, :, :, k] = np.clip(value[33:] >> 8, 0, 255)
    return rgb


def decode(base, cid):
    """Return only non-study frames on the test set; do not use PNG frames as donors."""
    f = Path(base) / f"M_{cid:04d}_compare.mp4"
    buf = f.read_bytes()
    digest = hashlib.sha1(b"blob " + str(len(buf)).encode() + b"\0" + buf).hexdigest()
    if digest != CLIPS[cid]:
        raise ValueError(f"Wrong montage or altered source: {f.name}")
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(f),
               "-map", "0:v:0", "-frames:v", "82", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    else:
        ffdir = Path(sysconfig.get_path("purelib")) / "gradio/templates/frontend/static/ffmpeg"
        if not (ffdir / "ffmpeg-core.wasm").exists() or not shutil.which("node"):
            raise RuntimeError("Requires FFmpeg on PATH or Gradio's bundled ffmpeg-core and Node")
        cmd = ["node", "--no-warnings", str(Path(__file__).with_name("decode_yuv.mjs")),
               str(ffdir), str(f)]
    payload = subprocess.check_output(cmd, timeout=90)
    yuv = np.frombuffer(payload, dtype=np.uint8).reshape(FRAMES, H*W*3//2)
    idx = np.arange(FRAMES) if cid in DEV else np.flatnonzero(np.arange(FRAMES) % 20)
    return dict(
        overlay=_to_rgb(yuv, 0, 0, idx),
        baseline=_to_rgb(yuv, 456, 256, idx),
        reference=_to_rgb(yuv, 912, 256, idx),
        frames=idx, blob=digest, yuv_sha256=hashlib.sha256(payload).hexdigest()
    )
