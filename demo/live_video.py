"""Local, short-clip Coherent Video-OSOR inference. No uploads are retained."""
from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

MAX_BYTES = 16 * 1024**2
MAX_FRAMES = 81
TIME_BUDGET = 600
logger = logging.getLogger(__name__)


def prepare_video(pipe):
    """Only advertise live inference with the complete, offline-capable pipeline."""
    import torch
    import background_atlas  # noqa: F401 - fail early without SciPy
    from torchvision.models.optical_flow import Raft_Large_Weights
    from video_osor import RAFTFlowEstimator

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required")
    encoders = subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-encoders"], timeout=10, stderr=subprocess.DEVNULL,
    )
    if b" libx264 " not in encoders:
        raise RuntimeError("ffmpeg must include libx264")
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(Raft_Large_Weights.DEFAULT.url).name
    if not checkpoint.is_file():
        raise RuntimeError("cache torchvision RAFT-Large weights before starting the demo")
    pipe.flow = RAFTFlowEstimator(device=str(pipe.device))


def _save(upload, path):
    if not isinstance(upload, UploadFile):
        raise HTTPException(400, "请选择原视频和黑白掩码视频。")
    size = upload.size
    if size is None or size > MAX_BYTES:
        raise HTTPException(413, "每个视频不能超过 16 MB。")
    if not size:
        raise HTTPException(400, "请重新选择非空的 MP4 文件。")
    with path.open("xb") as out:
        shutil.copyfileobj(upload.file, out, length=256 * 1024)


def _source(path):
    # Fixed container and file-only protocol: no playlists, external references or URLs.
    return ["-v", "error", "-f", "mov", "-protocol_whitelist", "file", "-i", str(path)]


def _probe(path):
    cmd = [
        "ffprobe", *_source(path), "-select_streams", "v:0", "-show_entries",
        "stream=width,height,codec_name,avg_frame_rate,nb_frames:stream_side_data=rotation",
        "-of", "json",
    ]
    output = subprocess.check_output(cmd, timeout=12, stderr=subprocess.DEVNULL)
    stream = json.loads(output)["streams"][0]
    w, h = int(stream["width"]), int(stream["height"])
    rotation = next((int(d["rotation"]) for d in stream.get("side_data_list", []) if "rotation" in d), 0)
    if rotation % 90 or stream["codec_name"] not in ("h264", "hevc", "mpeg4"):
        raise HTTPException(400, "请选择标准方向的 H.264 或 H.265 MP4 视频。")
    if rotation % 180:
        w, h = h, w
    fps = Fraction(stream["avg_frame_rate"])
    if min(w, h) < 128 or max(w, h) > 3840 or max(w, h) > 3 * min(w, h) or not 1 <= fps <= 120:
        raise HTTPException(400, "请使用短边至少 128 像素、长边不超过 3840 像素且宽高比不超过 3:1 的短片。")
    if int(stream.get("nb_frames", 0)) > MAX_FRAMES:
        raise HTTPException(400, "视频过长，请裁到 81 帧以内。")
    return w, h, fps


def _decode(path, tw, th, mask=False):
    import numpy as np

    cmd = [
        "ffmpeg", "-nostdin", "-xerror", "-threads", "2", *_source(path), "-map", "0:v:0",
        "-vf", f"scale={tw}:{th}:flags={'neighbor' if mask else 'bicubic'}",
        "-fps_mode", "passthrough", "-frames:v", str(MAX_FRAMES + 1),
        "-f", "rawvideo", "-pix_fmt", "gray" if mask else "rgb24", "-threads", "1", "-",
    ]
    data = subprocess.check_output(cmd, timeout=30, stderr=subprocess.DEVNULL)
    frame_size = tw * th * (1 if mask else 3)
    count, remainder = divmod(len(data), frame_size)
    if remainder or not 2 <= count <= MAX_FRAMES:
        raise HTTPException(400, "请选择 2 到 81 帧的 MP4 短片。")
    values = np.frombuffer(data, np.uint8)
    if mask:
        return (values.reshape(count, th, tw) >= 128).astype(np.uint8) * 255
    return values.reshape(count, th, tw, 3).copy()


def _read_pair(directory, video, mask, resolution):
    first = directory / "input.mp4"
    second = directory / "mask.mp4"
    _save(video, first)
    _save(mask, second)
    try:
        w, h, fps = _probe(first)
        mw, mh, mask_fps = _probe(second)
        if (w, h) != (mw, mh) or abs(fps - mask_fps) > .01:
            raise HTTPException(400, "原视频与掩码的画幅和帧率必须一致。")
        scale = min(1, min(resolution, 512) / min(w, h), 960 / max(w, h))
        tw, th = (math.ceil(edge * scale / 16) * 16 for edge in (w, h))
        frames = _decode(first, tw, th)
        masks = _decode(second, tw, th, mask=True)
    except (KeyError, ValueError, IndexError, ZeroDivisionError, subprocess.SubprocessError) as exc:
        raise HTTPException(400, "视频无法解码，请检查两个 MP4 文件。") from exc
    if len(frames) != len(masks):
        raise HTTPException(400, "原视频和掩码视频的帧数不同。")
    if not masks.any() or masks.all():
        raise HTTPException(400, "黑白掩码应以白色标出目标，黑色保留背景。")
    return frames, masks, fps


def _encode(frames, fps, dest):
    n, h, w, _ = frames.shape
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-frames:v", str(n),
        "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart", str(dest),
    ]
    subprocess.run(cmd, input=frames.tobytes(), check=True, timeout=60, stderr=subprocess.DEVNULL)
    return dest.read_bytes()


def _infer(pipe, frames, masks):
    from video_osor import VideoOSORConfig

    deadline = time.monotonic() + TIME_BUDGET

    def check_time():
        if time.monotonic() >= deadline:
            raise TimeoutError("video time budget exceeded")

    result, _ = pipe.process_sequence(
        frames, masks, VideoOSORConfig(mode="coherent", seed=42),
        flow_batch_size=1, check_time=check_time,
    )
    check_time()
    return result


def _run(video, mask, pipe, lock, resolution):
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "正在处理另一个任务，请稍后再试。")
    start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="video-osor-") as temp:
            directory = Path(temp)
            frames, masks, fps = _read_pair(directory, video, mask, resolution)
            result = _infer(pipe, frames, masks)
            data = _encode(result, fps, directory / "result.mp4")
            return Response(data, media_type="video/mp4", headers={
                "Cache-Control": "no-store",
                "X-Frames": str(len(frames)),
                "X-Seconds": f"{time.perf_counter()-start:.2f}",
                "Content-Disposition": 'inline; filename="coherent.mp4"',
            })
    except HTTPException:
        raise
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(504, "视频处理超时，请缩短片段再试。") from exc
    except Exception as exc:
        logger.exception("Video inference failed")
        raise HTTPException(500, "视频处理失败，请检查推理服务或换用更短的片段。") from exc
    finally:
        lock.release()


async def remove(request: Request, pipe, lock, resolution):
    if pipe is None or pipe.flow is None:
        raise HTTPException(503, "视频模型尚未就绪。")
    # Reject oversized requests before the multipart parser spools them to disk.
    if request.headers.get("x-video-osor") != "1":
        raise HTTPException(400, "请从本页提交视频。")
    length = request.headers.get("content-length", "")
    if not length.isdecimal() or len(length) > 10 or int(length) > 2 * MAX_BYTES + 65536:
        raise HTTPException(413, "请上传两个不超过 16 MB 的 MP4 文件。")
    if lock.locked():
        raise HTTPException(409, "正在处理另一个任务，请稍后再试。")
    async with request.form(max_files=2, max_fields=0) as form:
        return await run_in_threadpool(
            _run, form.get("video"), form.get("mask"), pipe, lock, resolution,
        )
