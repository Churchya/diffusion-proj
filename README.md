![Out of the Mask：两人走过展柜前。逐帧 OSOR 把帆船也擦掉了，Coherent Video-OSOR 找回了帆船和底座。](docs/assets/out-of-the-mask.png)

<p align="center">
  <strong>基于一步扩散与跨帧背景重建的视频物体擦除</strong><br>
  <strong>简体中文</strong> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <a href="demo/README.md">演示</a> ·
  <a href="docs/course/report/report.pdf">技术报告</a> ·
  <a href="docs/course/poster/poster.pdf">海报</a> ·
  <a href="docs/course/slides/Out-of-the-Mask.pdf">幻灯片</a> (<a href="docs/course/slides/Out-of-the-Mask.pptx">PPTX</a>) ·
  <a href="docs/evaluation/README.md">评测</a>
</p>

**擦掉行人，怎么把身后的帆船留下来？** 封面三张图都取自 PROVE-M 视频 `M_0043` 的第 60 帧（从 0 计），裁切位置相同。逐帧 OSOR 把帆船和底座一起填成了墙面。**Coherent Video-OSOR** 从其他帧找回了两者的轮廓，但船尾和底座边缘仍有缺损。

我们沿用 [OSOR](https://github.com/Zhouqm-Git/osor) 的预训练权重，每帧做一步扩散，用[光流](video_osor.py)对齐相邻帧的噪声和编辑范围。再从整段视频中寻找[露出过的背景](background_atlas.py)：同一位置至少要有三帧颜色吻合，才考虑回填。为避免带回阴影和反射，我们跳过模型已明显改动的像素。证据不足时保留时序扩散结果。干净参考帧只用于评分。

## 实验结果

我们在 PROVE-M 上评测了 **80 段视频**，每段 81 帧、16 fps，短边 512 像素。先逐段计算，再对视频等权平均。

| 方法 | 掩码内 MAE ↓ | 跨帧误差 ↓ |
| :--- | ---: | ---: |
| 逐帧 OSOR | 17.3825 | 0.019902 |
| Coherent Video-OSOR | **15.1081** | **0.010330** |
| 相对降幅 | **13.1%** | **48.1%** |

掩码内 MAE 衡量 RGB 与干净背景的平均绝对差（0–255）。62 段误差降低，18 段升高。跨帧误差衡量光流对齐后擦除区域的帧间差异，80 段均降低；降幅不等于肉眼感受到的闪烁减少比例。

**排除开发或此前看过的 16 段后**，剩余 64 段的两项误差相对逐帧 OSOR 分别降低 **10.9%** 和 **46.3%**。这些视频包含模拟镜头运动，大视差、动态背景和持续遮挡仍可能导致重建失败。

<details>
<summary>跨帧回填的贡献、逐段数据与封面来源</summary>

两组共用同一份时序扩散结果。加入回填后，80 段的掩码内 MAE 从 16.4729 降到 15.1081（下降 8.3%），32 段改善、44 段不变、4 段变差。例如 `M_0076` 从 6.158 升至 7.369。

封面三格依次来自输入、逐帧 OSOR 和 Coherent Video-OSOR。裁切范围均为 `x=[78,678), y=[0,512)`，未调色。[早期视频归档](examples/prove_m_summary.json)不含 Coherent Video-OSOR，未用于上表。

[实验设置与排除名单](docs/evaluation/README.md) · [逐段三方法结果与 RGB 哈希](docs/evaluation/scores.csv) · [分组汇总](docs/evaluation/summary.json)

</details>

## 本地演示

回放仓库自带的样例无需 GPU、权重或数据集。以下命令适用于 Linux 和 macOS。

```bash
git clone https://github.com/Churchya/diffusion-proj.git
cd diffusion-proj
python -m venv .venv
source .venv/bin/activate
python -m pip install fastapi uvicorn python-multipart Pillow
DEMO_PRELOAD=0 python demo/server.py
```

打开[本地演示页](http://127.0.0.1:7860/)回放视频。配置好模型后，把 `DEMO_PRELOAD=0` 改为 `DEMO_PRELOAD=1` 重启服务，即可上传图片并手绘掩码。配置 FFmpeg、FFprobe 并缓存 RAFT 权重后，还可在 [Video](http://127.0.0.1:7860/#live-video) 中上传原片与匹配的掩码视频，运行视频擦除。[Windows 预览与远程端口转发](demo/README.md)

## 处理自己的视频

准备原视频和逐帧对齐的二值掩码视频，**白色标记要擦掉的物体**。程序不自动跟踪目标，也不需要干净参考视频。

<details>
<summary>首次使用：安装推理环境与模型</summary>

在仓库根目录执行。需要 NVIDIA GPU 和支持 `libx264` 的 FFmpeg（含 `ffprobe`）。下例适用于 Linux、Python 3.10 和 CUDA 12.8；已有兼容的 PyTorch 与 torchvision 时跳过对应安装命令。

```bash
git submodule update --init --recursive
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

[模型清单](assets/model.tsv)包含 [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1)（`assets/sdxl/`）和 [OSOR Phase II](https://huggingface.co/QinmingZhou/OSOR)（`assets/osor-phase2.pth`），共约 10 GB。若本地已有这些文件，可直接校验。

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

首次运行会缓存提示词嵌入。视频还需要 torchvision 的 RAFT-Large 默认权重，缓存缺失时会自动下载。离线运行前请提前准备。

</details>

```bash
python demo_cli.py video \
  --mode coherent --seed 42 \
  --input input.mp4 --mask mask.mp4 \
  --output result.mp4 --resolution 512
```

要运行完整方法，请保留 `--mode coherent`。默认模式 `ours` 只做时序处理，不回填背景。更多选项见 [CLI](demo_cli.py) 或 `python demo_cli.py video --help`。

## 单图擦除

```bash
python demo_cli.py image \
  --input input.png --mask mask.png \
  --output result.png --alpha-out alpha.png
```

在 [CORNE-Val 的 218 对图像](examples/corne_comparison4.json)上，我们只圈出物体。给 OSOR 加入像素级 Alpha 合成后，全图 PSNR 从 28.22 提高到 33.17 dB，物体区域仅从 22.83 提高到 22.88 dB。主要变化是保留了更多原始背景。[查看四种方法的同图对照](examples/corne_comparison4.jpg)

<details>
<summary>复跑单图基线与回归测试</summary>

按 [CORNE-Val 清单](assets/corne.tsv)准备输入、干净背景、物体和效果掩码。若使用原 AutoDL 路径 `/root/autodl-tmp/clh/code/osor`，[fetch.sh](fetch.sh) 可通过 `bash fetch.sh model` 和 `bash fetch.sh corne` 分别获取权重和数据，需要 curl 和 aria2c。

```bash
python run.py --inspect
python run.py --backend sdxl --limit 8 --masks object
python run.py --backend osor --limit 8 --masks object
python eval_corne_enhanced.py --limit 8 --masks object
```

`--limit 0` 使用全部完整配对。`--masks object effect eroded` 依次测试物体、含附带效果、向内腐蚀的掩码。结果写入 `runs/`。SDXL 用 FP16、25 步，OSOR 用 BF16、1 步；计时比较需考虑精度差异。

[ObjectClear](https://github.com/zjx0101/ObjectClear) 另需[独立权重](assets/objectclear.tsv)及 OpenCV 4.11。准备好后运行 `python run.py --backend objectclear --limit 8 --masks object`。原 AutoDL 批处理见 [objectclear.sh](objectclear.sh)。

无需模型即可检查背景回填与校正逻辑：

```bash
python -m unittest -v test_background_atlas test_visible_refine
```

</details>

[OSOR 论文](https://arxiv.org/abs/2606.28094) · [固定的上游版本](https://github.com/Zhouqm-Git/osor/tree/d5b68e822996d61aae6ba612e5e9b5a14f576879) · [课程材料与排版源码](docs/course/README.md)
