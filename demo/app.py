#!/usr/bin/env python3
"""Interactive object-removal demo for SDXL-Inpainting and OSOR-SDXL.

Run from the repository root:
    CUDA_VISIBLE_DEVICES=2 python demo/app.py
"""

import math
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

# Keep gradio/httpx away from the local mihomo proxy.
for _key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_key, None)
os.environ["NO_PROXY"] = "*"

import gradio as gr
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
ASSETS = ROOT / "assets"
sys.path.insert(0, str(CODE))

import run  # noqa: E402

DEVICE = os.environ.get("DEMO_DEVICE", "cuda:0")
RESOLUTION = int(os.environ.get("DEMO_RESOLUTION", "512"))
PREDICTORS = {}
LOAD_LOCK = threading.Lock()
SAMPLES = ["000000", "000032", "000078", "000100"]

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.red,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_sm,
    font=[
        "IBM Plex Sans",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "PingFang SC",
        "Microsoft YaHei",
        "system-ui",
        "sans-serif",
    ],
    font_mono=["IBM Plex Mono", "DejaVu Sans Mono", "SFMono-Regular", "Consolas", "monospace"],
)

CSS = r"""
:root {
  --paper: #f6f4ef;
  --surface: #fffdf8;
  --ink: #1c1e1b;
  --muted: #6f7168;
  --line: #d8d4ca;
  --accent: #c4472d;
  --osor: #2d6a5a;
  --sdxl: #7c7e77;
  --mono: "IBM Plex Mono", "DejaVu Sans Mono", "SFMono-Regular", Consolas, monospace;
  --sans: "IBM Plex Sans", "Noto Sans CJK SC", "Noto Sans SC", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
}

body, .gradio-container {
  background: var(--paper) !important;
  color: var(--ink) !important;
  font-family: var(--sans) !important;
}

.gradio-container {
  max-width: 1320px !important;
  margin: 0 auto !important;
  padding: 0 32px 40px !important;
}

footer { display: none !important; }

#app-header {
  border-top: 3px solid var(--ink);
  padding: 22px 0 24px;
  border-bottom: 1px solid var(--line);
}

.kicker {
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: .12em;
  text-transform: uppercase;
  color: var(--muted);
}

.kicker::before {
  content: "";
  display: inline-block;
  width: 8px;
  height: 8px;
  margin-right: 9px;
  background: var(--accent);
  vertical-align: 0;
}

#app-header h1 {
  margin: 14px 0 10px;
  font-size: clamp(34px, 4.6vw, 54px);
  line-height: 1.06;
  font-weight: 500;
  letter-spacing: -.045em;
}

#app-header h1 .accent { color: var(--accent); }

#app-header .lede {
  max-width: 760px;
  margin: 0;
  font-size: 15px;
  line-height: 1.75;
  color: var(--muted);
}

.meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 18px;
}

.meta {
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: .06em;
  color: var(--muted);
  border: 1px solid var(--line);
  padding: 5px 8px;
  background: rgba(255, 253, 248, .55);
}

.step {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 28px 0 10px;
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: .14em;
  text-transform: uppercase;
  color: var(--muted);
}

.step::before {
  content: "";
  width: 26px;
  height: 1px;
  background: var(--accent);
}

.step b { color: var(--ink); font-weight: 500; }

#editor-block, #control-block, #osor-panel, #sdxl-panel {
  border: 1px solid var(--line) !important;
  background: var(--surface) !important;
  border-radius: 3px !important;
  box-shadow: none !important;
}

#editor-block { padding: 10px !important; }
#control-block { padding: 18px !important; }
#osor-panel, #sdxl-panel { padding: 14px !important; }

#editor-block .block, #control-block .block, #osor-panel .block, #sdxl-panel .block {
  border: none !important;
  box-shadow: none !important;
  background: transparent !important;
}

#mode-radio label {
  border: 1px solid var(--line) !important;
  border-radius: 2px !important;
  padding: 9px 11px !important;
  margin-bottom: 7px !important;
  background: transparent !important;
}

#mode-radio label:has(input:checked) {
  border-color: var(--accent) !important;
  background: #fff6f1 !important;
  color: var(--ink) !important;
}

#mode-radio label span { font-size: 13px !important; }

#run-button {
  background: var(--accent) !important;
  border: 1px solid var(--accent) !important;
  color: #fffaf2 !important;
  border-radius: 2px !important;
  font-family: var(--mono) !important;
  font-size: 11px !important;
  letter-spacing: .08em;
  text-transform: uppercase;
  padding: 11px 14px !important;
  margin-top: 10px;
}

#run-button:hover { background: #a83a24 !important; }

.watch {
  border-top: 1px solid var(--line);
  margin-top: 14px;
  padding-top: 12px;
}

.watch-title {
  font-family: var(--mono);
  font-size: 10px;
  letter-spacing: .12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 6px;
}

.watch ol { margin: 0; padding-left: 16px; }
.watch li { font-size: 12px; line-height: 1.7; color: var(--muted); }

.hint {
  font-size: 12px;
  line-height: 1.7;
  color: var(--muted);
  margin: 10px 0 0;
}

#status-line .status,
#summary-line {
  font-family: var(--mono);
  font-size: 11px;
  line-height: 1.6;
  color: var(--muted);
  border-top: 1px solid var(--line);
  padding-top: 10px;
  margin-top: 12px;
}

#status-line .status.ok { color: var(--osor); }
#status-line .status.error { color: var(--accent); }

.result-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 9px;
}

.result-title {
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: .08em;
  text-transform: uppercase;
}

.result-title.osor { color: var(--osor); }
.result-title.sdxl { color: var(--sdxl); }

.result-note {
  font-family: var(--mono);
  font-size: 10px;
  color: var(--muted);
  text-align: right;
}

.result-meta {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
  min-height: 18px;
  margin-top: 7px;
}

#sample-block {
  border: 1px solid var(--line) !important;
  background: var(--surface) !important;
  border-radius: 3px !important;
  padding: 12px !important;
  margin-top: 14px;
}

#sample-strip img { border-radius: 2px; }

#sample-strip .caption,
#sample-strip .gallery-item .caption {
  font-family: var(--mono) !important;
  font-size: 10px !important;
  color: var(--muted) !important;
}

#app-footer {
  border-top: 1px solid var(--line);
  margin-top: 34px;
  padding-top: 12px;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  font-family: var(--mono);
  font-size: 10px;
  color: var(--muted);
}

@media (max-width: 880px) {
  .gradio-container { padding: 0 18px 32px !important; }
  #app-header h1 { font-size: 34px; }
  #app-header .lede { font-size: 14px; }
}
"""

HEADER = """
<header id="app-header">
  <div class="kicker">Diffusion GenAI · Course Project</div>
  <h1>物体与<span class="accent">阴影</span>擦除</h1>
  <p class="lede">
    用户通常只圈住物体，影子和反射会留在圈外。这个 demo 用同一张图、同一个 mask，
    对比 25 步 SDXL-Inpainting 与 1 步 OSOR-SDXL：前者只修复 mask 内区域，后者会尝试继续擦除圈外的附带效果。
  </p>
  <div class="meta-row">
    <span class="meta">OSOR-SDXL · PHASE II</span>
    <span class="meta">SDXL-INPAINTING · 25 STEPS</span>
    <span class="meta">CORNE-VAL · 218 PAIRS</span>
    <span class="meta">LOCAL INFERENCE · V100 32GB</span>
  </div>
</header>
"""

FOOTER = """
<footer id="app-footer">
  <span>官方 OSOR-SDXL Phase II 权重 · CORNE-Val</span>
  <span>512 px short side · 单图推理 · 不做训练</span>
</footer>
"""


def log(message):
    print(f"[demo] {message}", flush=True)


def get_predictor(label):
    backend = "osor" if label.lower().startswith("osor") else "sdxl"
    if backend in PREDICTORS:
        return backend, PREDICTORS[backend]
    with LOAD_LOCK:
        if backend not in PREDICTORS:
            log(f"loading {backend} on {DEVICE}")
            args = SimpleNamespace(
                backend=backend,
                device=DEVICE,
                steps=25,
                objectclear_steps=20,
                objectclear_guidance=1.0,
            )
            PREDICTORS[backend] = run.make_backend(args)
            log(f"loaded {backend}")
    return backend, PREDICTORS[backend]


def preload():
    for label in ("OSOR-SDXL", "SDXL-Inpainting"):
        try:
            get_predictor(label)
        except Exception as error:  # keep the server usable even if one checkpoint fails
            log(f"preload {label} failed: {error!r}")


def mask_from_editor(value):
    if not value:
        return None
    layers = value.get("layers") or []
    for layer in layers:
        if layer is None:
            continue
        rgba = layer.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"))
        if alpha.size and alpha.min() < 255 and alpha.max() > 0:
            return Image.fromarray(alpha, mode="L")
        rgb = np.asarray(rgba.convert("RGB"))
        mask = (rgb.max(axis=2) > 0).astype(np.uint8) * 255
        if mask.any():
            return Image.fromarray(mask, mode="L")
    return None


def prepare(image, mask, resolution=RESOLUTION):
    image = image.convert("RGB")
    mask = mask.convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    scale = min(1.0, resolution / min(image.size))
    size = tuple(max(16, math.ceil(length * scale / 16) * 16) for length in image.size)
    image = image.resize(size, Image.Resampling.LANCZOS)
    mask = mask.resize(size, Image.Resampling.NEAREST).point(lambda value: 255 if value >= 128 else 0)
    return image, mask


def load_example(sample):
    sample = (sample or "").strip()
    if not sample:
        raise gr.Error("请选择一个示例编号。")
    shot = ASSETS / "corne" / "shot" / f"{sample}.png"
    obj = ASSETS / "corne" / "mask_sam" / f"{sample}.png"
    if not shot.is_file() or not obj.is_file():
        raise gr.Error(f"示例 {sample} 不完整。")
    background = Image.open(shot).convert("RGB")
    mask = Image.open(obj).convert("L")
    overlay = Image.new("RGBA", background.size, (0, 0, 0, 0))
    red = Image.new("RGBA", background.size, (196, 71, 45, 170))
    overlay.paste(red, mask=mask)
    composite = Image.alpha_composite(background.convert("RGBA"), overlay).convert("RGB")
    return {"background": background, "layers": [overlay], "composite": composite}, f"已加载 CORNE-Val 示例 {sample}"


def run_ui(editor_value, mode, seed, progress=gr.Progress()):
    if not editor_value or editor_value.get("background") is None:
        raise gr.Error("请先上传一张图片。")
    image = editor_value["background"].convert("RGB")
    mask = mask_from_editor(editor_value)
    if mask is None or mask.getbbox() is None:
        raise gr.Error("请用画笔在图片上涂抹要擦除的物体。")

    image, mask = prepare(image, mask)
    if mode == "仅 OSOR":
        selected = [("OSOR-SDXL", "osor", "OSOR")]
    elif mode == "仅 SDXL":
        selected = [("SDXL-Inpainting", "sdxl", "SDXL")]
    else:
        selected = [("OSOR-SDXL", "osor", "OSOR"), ("SDXL-Inpainting", "sdxl", "SDXL")]

    results = {
        "osor": (None, '<div class="result-meta">— 未运行</div>'),
        "sdxl": (None, '<div class="result-meta">— 未运行</div>'),
    }
    times = {}
    for index, (label, key, short) in enumerate(selected):
        progress(index / len(selected) * 0.85, desc=f"加载 / 运行 {short}…")
        backend, predictor = get_predictor(label)
        start = time.perf_counter()
        output = predictor(image, mask, int(seed))
        seconds = time.perf_counter() - start
        results[key] = (
            output,
            f'<div class="result-meta">{short} · {seconds:.2f} s · {image.width}×{image.height}</div>',
        )
        times[key] = seconds

    progress(0.95, desc="整理结果…")
    if len(times) == 2:
        speedup = times["sdxl"] / times["osor"] if times["osor"] else 0
        summary = (
            f'<div id="summary-line">OSOR {times["osor"]:.2f} s · '
            f'SDXL {times["sdxl"]:.2f} s · OSOR 快 {speedup:.1f}×</div>'
        )
        status_html = '<div class="status ok">对比完成：OSOR 与 SDXL 结果已生成。</div>'
    else:
        key = next(iter(times))
        summary = f'<div id="summary-line">{key.upper()} 完成 · {times[key]:.2f} s</div>'
        status_html = f'<div class="status ok">{key.upper()} 结果已生成。</div>'

    return (
        results["osor"][0],
        results["osor"][1],
        results["sdxl"][0],
        results["sdxl"][1],
        summary,
        status_html,
    )


def pick_sample(evt: gr.SelectData):
    value, message = load_example(SAMPLES[evt.index])
    return value, f'<div class="status ok">{message}</div>'


INITIAL_VALUE, INITIAL_STATUS = load_example(SAMPLES[0])

with gr.Blocks(title="物体与阴影擦除 Demo") as demo:
    gr.HTML(HEADER)

    with gr.Row(equal_height=False):
        with gr.Column(scale=7, min_width=430):
            gr.HTML('<div class="step"><b>01</b> / 输入与 MASK</div>')
            with gr.Column(elem_id="editor-block"):
                editor = gr.ImageEditor(
                    value=INITIAL_VALUE,
                    show_label=False,
                    container=True,
                    type="pil",
                    image_mode="RGBA",
                    sources=["upload", "clipboard"],
                    brush=gr.Brush(colors=["#c4472d"], default_color="#c4472d", color_mode="fixed"),
                    eraser=gr.Eraser(default_size=20),
                    layers=gr.LayerOptions(allow_additional_layers=False, layers=["mask"]),
                    format="png",
                    height=520,
                )
            gr.HTML(
                '<p class="hint">用画笔涂抹要擦除的物体。OSOR 会尝试继续修改红圈外的阴影和反射；'
                'SDXL 只修复红圈内区域。</p>'
            )

        with gr.Column(scale=5, min_width=330):
            gr.HTML('<div class="step"><b>02</b> / 运行</div>')
            with gr.Column(elem_id="control-block"):
                mode = gr.Radio(
                    choices=["对比两种方法", "仅 OSOR", "仅 SDXL"],
                    value="对比两种方法",
                    show_label=False,
                    container=False,
                    elem_id="mode-radio",
                )
                seed = gr.Slider(0, 10000, value=42, step=1, label="随机种子")
                run_button = gr.Button("开始对比", variant="primary", elem_id="run-button")
                status = gr.HTML(
                    f'<div class="status ok">{INITIAL_STATUS}，点击“开始对比”。</div>',
                    elem_id="status-line",
                )
                gr.HTML(
                    '<p class="hint">服务启动后会在后台预加载权重（约 2–3 分钟）；'
                    '加载完成后 OSOR 约 5 秒，SDXL 约 11 秒。</p>'
                )
                gr.HTML(
                    '<div class="watch">'
                    '<div class="watch-title">观察点</div>'
                    '<ol>'
                    '<li>红圈外的影子、反射是否被擦掉？</li>'
                    '<li>背景是否被误改？</li>'
                    '<li>一步与 25 步的耗时差。</li>'
                    '</ol>'
                    '</div>'
                )

    with gr.Column(elem_id="sample-block"):
        gr.HTML('<div class="step"><b>SOURCE</b> / CORNE-VAL 示例</div>')
        gallery = gr.Gallery(
            value=[(str(ASSETS / "corne" / "shot" / f"{sample}.png"), f"CORNE {sample}") for sample in SAMPLES],
            columns=4,
            rows=1,
            height=150,
            allow_preview=False,
            show_label=False,
            container=False,
            object_fit="cover",
            elem_id="sample-strip",
        )
        gr.HTML('<p class="hint">点击任意缩略图加载示例。</p>')

    gr.HTML('<div class="step"><b>03</b> / 结果</div>')
    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            with gr.Column(elem_id="osor-panel"):
                gr.HTML(
                    '<div class="result-head">'
                    '<span class="result-title osor">OSOR-SDXL</span>'
                    '<span class="result-note">1 STEP · EFFECT-AWARE</span>'
                    '</div>'
                )
                osor_image = gr.Image(show_label=False, container=False, height=300, elem_id="osor-image")
                osor_meta = gr.HTML('<div class="result-meta">— 未运行</div>')
        with gr.Column(scale=1):
            with gr.Column(elem_id="sdxl-panel"):
                gr.HTML(
                    '<div class="result-head">'
                    '<span class="result-title sdxl">SDXL-INPAINTING</span>'
                    '<span class="result-note">25 STEPS · BASELINE</span>'
                    '</div>'
                )
                sdxl_image = gr.Image(show_label=False, container=False, height=300, elem_id="sdxl-image")
                sdxl_meta = gr.HTML('<div class="result-meta">— 未运行</div>')

    summary = gr.HTML(
        '<div id="summary-line">示例 000000 已加载；可直接开始对比，或点击下方缩略图换图。</div>'
    )
    gr.HTML(FOOTER)

    run_button.click(
        run_ui,
        inputs=[editor, mode, seed],
        outputs=[osor_image, osor_meta, sdxl_image, sdxl_meta, summary, status],
    )
    gallery.select(pick_sample, inputs=None, outputs=[editor, status])

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    timer = threading.Timer(15, preload)
    timer.daemon = True
    timer.start()
    demo.launch(
        theme=THEME,
        css=CSS,
        server_name=os.environ.get("DEMO_HOST", "0.0.0.0"),
        server_port=int(os.environ.get("DEMO_PORT", "7860")),
        share=False,
        show_error=True,
    )
