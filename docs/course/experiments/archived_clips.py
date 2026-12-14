"""Deterministic decode of the eleven archived montages. No inference here."""
import hashlib
from pathlib import Path
import shutil
import struct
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
FRAMES = 81
PORTRAIT = frozenset({5, 13, 38})
TRIM = 33


def grid_shape(cid, buf):
    """Resolve *verified* archive layouts from their MP4 sample descriptions.

    Only used on the Git-blob-pinned AVC files above; not a general MP4 parser.
    A 768x912 portrait grid and a 1368x512 landscape grid have the same
    sample count. Length alone cannot distinguish them. Validate two independent
    MP4 fields against the expected orientation before unpacking any planes.
    """
    if cid not in CLIPS:
        raise ValueError("Unknown montage")
    expected = (912, 768) if cid in PORTRAIT else (512, 1368)
    # Pinned single-track files: stsd contains exactly one AVC sample entry.
    header = buf.index(b"moov")
    stsd = buf.index(b"stsd", header)
    avc = stsd + 16
    if buf[avc:avc+4] != b"avc1":
        raise ValueError("Expected AVC sample description")
    w, h = struct.unpack_from(">HH", buf, avc + 28)
    tkhd = buf.index(b"tkhd", header)
    track_end = tkhd - 4 + struct.unpack_from(">I", buf, tkhd - 4)[0]
    tw, th = struct.unpack_from(">II", buf, track_end - 8)
    if (h, w) != expected or (th, tw) != (h << 16, w << 16):
        raise ValueError(f"Unexpected montage dimensions for M_{cid:04d}")
    return h, w


def _to_rgb(yuv, left, top, sample, shape):
    """BT.601 limited range, fixed integer rounding, nearest 4:2:0 chroma."""
    H, W = shape
    ph, pw = H // 2, W // 3
    split = H * W
    raw_y = yuv[:, :split].reshape(len(yuv), H, W)
    raw_uv = yuv[:, split:].reshape(len(yuv), 2, H // 2, W // 2)
    rgb = np.empty((len(sample), ph - TRIM, pw, 3), dtype=np.uint8)
    for j, i in enumerate(sample):
        luma = raw_y[i, top:top + ph, left:left + pw].astype(np.int32) - 16
        cb, cr = raw_uv[i, :, top//2:top//2 + ph//2, left//2:left//2 + pw//2].astype(np.int32) - 128
        cb = cb.repeat(2, axis=0).repeat(2, axis=1)
        cr = cr.repeat(2, axis=0).repeat(2, axis=1)
        offset = 298 * luma + 128
        for k, value in enumerate((offset + 409 * cr,
                                   offset - 100 * cb - 208 * cr,
                                   offset + 516 * cb)):
            rgb[j, :, :, k] = np.clip(value[TRIM:] >> 8, 0, 255)
    return rgb


def decode(base, cid):
    """Return only non-study frames on the test set; do not use PNG frames as donors."""
    f = Path(base) / f"M_{cid:04d}_compare.mp4"
    buf = f.read_bytes()
    digest = hashlib.sha1(b"blob " + str(len(buf)).encode() + b"\0" + buf).hexdigest()
    if digest != CLIPS[cid]:
        raise ValueError(f"Wrong montage or altered source: {f.name}")
    H, W = grid_shape(cid, buf)
    ph, pw = H // 2, W // 3
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(f),
               "-map", "0:v:0", "-frames:v", "82", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    else:
        ffdir = Path(sysconfig.get_path("purelib")) / "gradio/templates/frontend/static/ffmpeg"
        if not (ffdir / "ffmpeg-core.wasm").exists() or not shutil.which("node"):
            raise RuntimeError("Requires FFmpeg on PATH or Gradio's bundled ffmpeg-core and Node")
        cmd = ["node", "--no-warnings", str(Path(__file__).with_name("decode_yuv.mjs")),
               str(ffdir), str(f), str(W), str(H)]
    payload = subprocess.check_output(cmd, timeout=90)
    yuv = np.frombuffer(payload, dtype=np.uint8).reshape(FRAMES, H*W*3//2)
    idx = np.arange(FRAMES) if cid in DEV else np.flatnonzero(np.arange(FRAMES) % 20)
    return dict(
        overlay=_to_rgb(yuv, 0, 0, idx, (H, W)),
        baseline=_to_rgb(yuv, pw, ph, idx, (H, W)),
        reference=_to_rgb(yuv, 2*pw, ph, idx, (H, W)),
        frames=idx, blob=digest, yuv_sha256=hashlib.sha256(payload).hexdigest()
    )
