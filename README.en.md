![Out of the Mask: two people pass a model ship. Framewise OSOR removes the ship as well. Coherent Video-OSOR recovers the ship and its pedestal.](docs/assets/out-of-the-mask.png)

<p align="center">
  <strong>Video Object Removal with One-Step Diffusion and Cross-Frame Background Reconstruction</strong><br>
  <a href="README.md">简体中文</a> · <strong>English</strong>
</p>

<p align="center">
  <a href="demo/README.md">Demo</a> ·
  <a href="docs/course/report/report.pdf">Report</a> ·
  <a href="docs/course/poster/poster.pdf">Poster</a> ·
  <a href="docs/course/slides/Out-of-the-Mask.pdf">Slides</a> (<a href="docs/course/slides/Out-of-the-Mask.pptx">PPTX</a>) ·
  <a href="docs/evaluation/README.md">Evaluation</a>
</p>

**How do you remove the people without losing the ship behind them?** The three panels show the same crop of frame 60 (zero-based) from PROVE-M clip `M_0043`. Framewise OSOR paints a bare wall where the ship and its pedestal should be. **Coherent Video-OSOR** recovers their outlines from other frames, though some detail around the stern and the base is still missing.

We use the pretrained [OSOR](https://github.com/Zhouqm-Git/osor) weights for one diffusion step per frame. [Optical flow](video_osor.py) aligns noise and edit regions across neighboring frames. We then [look for visible background](background_atlas.py) throughout the clip. To avoid reintroducing shadows and reflections, we discard pixels that the model has already changed substantially. Reconstruction requires at least three aligned frames to agree on color. Elsewhere, we keep the temporal diffusion output. Clean reference frames are used only for scoring.

## Results

We evaluated **80 PROVE-M clips**, each with 81 frames at 16 fps. The shorter frame dimension was 512 pixels. Each clip counts equally.

| Method | Masked MAE ↓ | Warp error ↓ |
| :--- | ---: | ---: |
| Framewise OSOR | 17.3825 | 0.019902 |
| Coherent Video-OSOR | **15.1081** | **0.010330** |
| Relative reduction | **13.1%** | **48.1%** |

Masked MAE measures absolute RGB error against the clean background on a 0–255 scale. It fell on 62 clips and rose on 18. Warp error measures the difference between adjacent frames in the edited region after optical-flow alignment. It fell on all 80 clips. Its reduction does not translate directly into a percentage drop in visible flicker.

**Excluding 16 clips used during development or viewed beforehand** leaves 64 of the original 80. On this subset, the two errors fell by **10.9%** and **46.3%** relative to framewise OSOR. PROVE-M includes simulated camera motion. Strong parallax, moving backgrounds and prolonged occlusion can still cause errors.

<details>
<summary>Ablation, per-clip scores and cover provenance</summary>

Holding the temporal diffusion output fixed, reconstruction lowered mean masked MAE from 16.4729 to 15.1081 (8.3%) across the 80 clips. It helped on 32, left 44 unchanged and hurt on 4. On `M_0076`, for example, MAE rose from 6.158 to 7.369.

The cover shows the input, framewise OSOR and Coherent Video-OSOR. All panels use the same crop, `x=[78,678), y=[0,512)`, with no color adjustments. The [earlier video archive](examples/prove_m_summary.json) predates Coherent Video-OSOR and is not used in the table.

[Protocol and exclusions](docs/evaluation/README.md) · [Per-clip scores and RGB hashes](docs/evaluation/scores.csv) · [Group summaries](docs/evaluation/summary.json)

</details>

## Preview the demo

Replay the included examples without a GPU, model weights or datasets. On Linux or macOS:

```bash
git clone https://github.com/Churchya/diffusion-proj.git
cd diffusion-proj
python -m venv .venv
source .venv/bin/activate
python -m pip install fastapi uvicorn python-multipart Pillow
DEMO_PRELOAD=0 python demo/server.py
```

Open the [local demo](http://127.0.0.1:7860/) to replay the videos. Once the models are installed, restart with `DEMO_PRELOAD=1` for live image uploads and hand-drawn masks. With FFmpeg, FFprobe and cached RAFT weights, you can also upload an MP4 clip and matching mask video under Video. [Windows preview and SSH port forwarding](demo/README.md)

## Process a video

Provide the original video and a frame-aligned binary mask video. **White marks the object to remove.** The pipeline does not track objects automatically or require a clean reference video.

<details>
<summary>First run: inference environment and checkpoints</summary>

Run these commands from the repository root. You need an NVIDIA GPU and FFmpeg with `libx264` and `ffprobe`. This example uses Linux, Python 3.10 and CUDA 12.8. Skip the PyTorch install if you already have a compatible torch and torchvision pair.

```bash
git submodule update --init --recursive
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

The [model manifest](assets/model.tsv) lists [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) (`assets/sdxl/`) and [OSOR Phase II](https://huggingface.co/QinmingZhou/OSOR) (`assets/osor-phase2.pth`), about 10 GB in total. If you have the files, skip to the checksum command.

```bash
(
  set -e
  while read -r url file bytes; do
    curl -fL --retry 3 --create-dirs -C - -o "$file" "$url"
    test "$(wc -c < "$file")" -eq "$bytes"
  done < assets/model.tsv
  sha256sum -c assets/model.sha256
)
```

The first run caches prompt embeddings. Video inference also uses torchvision's default RAFT-Large weights. They download on first use if missing, so cache them before running offline.

</details>

```bash
python demo_cli.py video \
  --mode coherent --seed 42 \
  --input input.mp4 --mask mask.mp4 \
  --output result.mp4 --resolution 512
```

Keep `--mode coherent` to run the full method. The default, `ours`, runs temporal processing without background reconstruction. See [the CLI](demo_cli.py) or run `python demo_cli.py video --help` for more options.

## Remove an object from a still image

```bash
python demo_cli.py image \
  --input input.png --mask mask.png \
  --output result.png --alpha-out alpha.png
```

On [218 CORNE-Val pairs](examples/corne_comparison4.json) with object-only masks, pixel-space alpha compositing raised full-image PSNR from 28.22 to 33.17 dB. Object-region PSNR barely changed, from 22.83 to 22.88 dB. Most of the gain came from preserving the original background. [Compare all four image methods](examples/corne_comparison4.jpg)

<details>
<summary>Reproduce the image baselines and run regression tests</summary>

Prepare the images, clean backgrounds, object masks and effect masks listed in the [CORNE-Val manifest](assets/corne.tsv). In the original AutoDL directory, `/root/autodl-tmp/clh/code/osor`, [fetch.sh](fetch.sh) can download weights with `bash fetch.sh model` and data with `bash fetch.sh corne`. It requires curl and aria2c.

```bash
python run.py --inspect
python run.py --backend sdxl --limit 8 --masks object
python run.py --backend osor --limit 8 --masks object
python eval_corne_enhanced.py --limit 8 --masks object
```

Use `--limit 0` for all complete pairs. Use `--masks object effect eroded` to test object-only, effect-inclusive and eroded masks. Outputs go to `runs/`. SDXL uses FP16 and 25 steps; OSOR uses BF16 and one step. The precision difference affects latency comparisons.

[ObjectClear](https://github.com/zjx0101/ObjectClear) requires [separate weights](assets/objectclear.tsv) and OpenCV 4.11. Once prepared, run `python run.py --backend objectclear --limit 8 --masks object`. See [objectclear.sh](objectclear.sh) for the original AutoDL batch workflow.

Test the reconstruction and refinement logic without loading models:

```bash
python -m unittest -v test_background_atlas test_visible_refine
```

</details>

[OSOR paper](https://arxiv.org/abs/2606.28094) · [Pinned upstream revision](https://github.com/Zhouqm-Git/osor/tree/d5b68e822996d61aae6ba612e5e9b5a14f576879) · [Course materials and sources](docs/course/README.md)
