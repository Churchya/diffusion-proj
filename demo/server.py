#!/usr/bin/env python3
"""FastAPI web showcase and live inference server.

Run from the repository root:
    DEMO_DEVICE=cuda:0 DEMO_PORT=7860 .venv/bin/python demo/server.py
Set DEMO_PRELOAD=0 to serve the page without loading checkpoints.
"""

import io
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
SITE = Path(__file__).resolve().parent / "site"
sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from demo import live_video  # noqa: E402

DEVICE = os.environ.get("DEMO_DEVICE", "cuda:0")
RESOLUTION = int(os.environ.get("DEMO_RESOLUTION", "512"))
PRELOAD = os.environ.get("DEMO_PRELOAD", "1") != "0"
SAMPLE_IDS = ("000078", "000000", "000032", "000100")
PREDICTORS = {}
VIDEO_PIPE = None
LOADING = set()
LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()

app = FastAPI(title="Out of the Mask — OSOR demo")
app.mount("/static", StaticFiles(directory=str(SITE)), name="static")


def prepare(image, mask):
    image = image.convert("RGB")
    mask = mask.convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    scale = min(1.0, RESOLUTION / min(image.size))
    size = tuple(max(16, math.ceil(length * scale / 16) * 16) for length in image.size)
    image = image.resize(size, Image.Resampling.LANCZOS)
    mask = mask.resize(size, Image.Resampling.NEAREST).point(lambda value: 255 if value >= 128 else 0)
    return image, mask


def get_predictor(method):
    global VIDEO_PIPE
    backend = "osor" if method == "osor" else "sdxl"
    if backend in PREDICTORS:
        return PREDICTORS[backend]
    with LOCK:
        if backend not in PREDICTORS:
            LOADING.add(backend)
            try:
                args = SimpleNamespace(
                    backend=backend,
                    device=DEVICE,
                    steps=25,
                    objectclear_steps=20,
                    objectclear_guidance=1.0,
                )
                if backend == "osor":
                    # One Phase-II checkpoint for stills and video. Image inference
                    # remains upstream infer(); only the video route uses coherent.
                    from video_osor import VideoOSORPipeline
                    VIDEO_PIPE = VideoOSORPipeline(device=DEVICE, load_flow=False)
                    PREDICTORS[backend] = run.osor_predictor(VIDEO_PIPE.osor.model, DEVICE)
                else:
                    PREDICTORS[backend] = run.make_backend(args)
            finally:
                LOADING.discard(backend)
    return PREDICTORS[backend]


def preload():
    for method in ("osor", "sdxl"):
        try:
            get_predictor(method)
            print(f"[demo] loaded {method}", flush=True)
        except Exception as error:
            print(f"[demo] preload {method} failed: {error!r}", flush=True)

    if VIDEO_PIPE is not None:
        LOADING.add("video")
        try:
            live_video.prepare_video(VIDEO_PIPE)
            print("[demo] loaded video", flush=True)
        except Exception as error:
            print(f"[demo] video unavailable: {error!r}", flush=True)
        finally:
            LOADING.discard("video")


def sample_path(sample, kind):
    if not re.fullmatch(r"\d{6}", sample or ""):
        raise HTTPException(status_code=404, detail="unknown sample")
    folders = {"shot": "shot", "mask": "mask_sam", "bg": "bg"}
    folder = folders.get(kind)
    if not folder:
        raise HTTPException(status_code=404, detail="unknown asset")
    path = ASSETS / "corne" / folder / f"{sample}.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="missing asset")
    return path


@app.get("/")
def index():
    return FileResponse(SITE / "index.html", media_type="text/html")


# Publish individual course artifacts, never an arbitrary path or the examples tree.
_ARCHIVE = {
    name: ROOT / "examples" / name
    for name in ("corne_comparison4.jpg", "corne_comparison4.json", "prove_m_summary.json")
}
_ARCHIVE.update({
    name: ROOT / "examples" / "prove_m" / name
    for name in (
        "M_0038_advantage.mp4", "M_0038_advantage_preview.png",
        "M_0017_advantage.mp4", "M_0017_advantage_preview.png",
    )
})

_ARCHIVE.update({
    name: ROOT / "docs" / "evaluation" / name
    for name in ("summary.json", "scores.csv")
})

_ARCHIVE["paired-comparison.png"] = (
    ROOT / "docs" / "course" / "experiments" / "paired" / "comparison.png"
)


@app.api_route("/archive/{name}", methods=["GET", "HEAD"])
def archive(name: str):
    path = _ARCHIVE.get(name)
    if path is None or not path.is_file() or path.resolve() != path:
        raise HTTPException(status_code=404, detail="Unknown archive asset")
    # FileResponse handles byte ranges, including seeking in the MP4s.
    return FileResponse(path)


@app.get("/api/status")
def status():
    return {
        "osor": "osor" in PREDICTORS,
        "sdxl": "sdxl" in PREDICTORS,
        "video": PRELOAD and VIDEO_PIPE is not None and VIDEO_PIPE.flow is not None,
        "loading": sorted(LOADING),
        "device": DEVICE,
        "preview": not PRELOAD,
    }


@app.get("/api/samples")
def list_samples():
    return [
        sample for sample in SAMPLE_IDS
        if (ASSETS / "corne" / "shot" / f"{sample}.png").is_file()
        and (ASSETS / "corne" / "mask_sam" / f"{sample}.png").is_file()
    ]


@app.get("/samples/{sample}/{kind}")
def sample(sample: str, kind: str):
    return FileResponse(sample_path(sample, kind), media_type="image/png")


@app.post("/api/remove-video")
async def remove_video(request: Request):
    return await live_video.remove(request, VIDEO_PIPE if PRELOAD else None, INFERENCE_LOCK, RESOLUTION)


@app.post("/api/remove")
def remove(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    method: str = Form(...),
    seed: int = Form(42),
):
    if not PRELOAD:
        raise HTTPException(status_code=503, detail="preview mode: inference disabled")
    if method not in ("osor", "sdxl"):
        raise HTTPException(status_code=400, detail="method must be osor or sdxl")
    try:
        source = Image.open(io.BytesIO(image.file.read())).convert("RGB")
        target_mask = Image.open(io.BytesIO(mask.file.read())).convert("L")
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"invalid image: {error}") from error

    source, target_mask = prepare(source, target_mask)
    predictor = get_predictor(method)
    start = time.perf_counter()
    try:
        with INFERENCE_LOCK:
            output = predictor(source, target_mask, int(seed))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"inference failed: {error}") from error
    seconds = time.perf_counter() - start

    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    return Response(
        buffer.getvalue(),
        media_type="image/png",
        headers={"X-Seconds": f"{seconds:.2f}", "Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    if PRELOAD:
        threading.Thread(target=preload, daemon=True).start()
    uvicorn.run(
        app,
        host=os.environ.get("DEMO_HOST", "127.0.0.1"),
        port=int(os.environ.get("DEMO_PORT", "7860")),
        log_level="warning",
    )
