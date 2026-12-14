# Demo

课程项目的展示网页 + 实时交互 demo：

- [**单图对照**](http://localhost:7860/#results)：切换四个场景，比较 SDXL、ObjectClear、原版 OSOR、OSOR + Alpha 与干净参考图。
- [**视频回放**](http://localhost:7860/#video)：拖动车库片段的时间轴，切换右侧对照，查看走廊出口灯的同位置原色放大。视频与指标来自仓库归档，不是现场推理或最新代码重跑。
- [**同帧放大**](http://localhost:7860/#motion)：把座椅、告示牌和可见背景分别放大，观察同一时刻的人物擦除与细节丢失。
- **实时 demo**：上传图片、画笔 mask，运行 OSOR-SDXL 与 SDXL-Inpainting，并排查看结果和耗时

![Demo screenshot](screenshot.jpg)

## 启动

在仓库根目录：

```sh
CUDA_VISIBLE_DEVICES=3 DEMO_DEVICE=cuda:0 .venv/bin/python demo/server.py
```

默认监听 `127.0.0.1:7860`。远程机器上用 VS Code 转发 7860 端口，或 SSH 隧道：

```sh
ssh -L 7860:127.0.0.1:7860 <host>
```

然后打开 `http://localhost:7860`。

只看展示页和随仓库附带的示例，不加载模型或数据集：

```sh
DEMO_PRELOAD=0 .venv/bin/python demo/server.py
```

预览模式下，单图对照和短视频均可直接查看。现场单图推理按钮停用；不需要下载额外媒体。若浏览器不支持 MP4，默认显示帧号 60 的静图。点击「五路原片」或「第 60 帧」可核对完整对照。

### Windows 本地预览（PowerShell）

在仓库根目录运行。仅预览无需 CUDA、PyTorch、模型权重或额外视频。

```powershell
python -m venv .venv-preview
.\.venv-preview\Scripts\python.exe -m pip install fastapi==0.166.0 uvicorn==0.56.0 python-multipart==0.0.34 Pillow==11.1.0
$env:DEMO_PRELOAD = '0'
.\.venv-preview\Scripts\python.exe demo/server.py
```

打开 [单图](http://127.0.0.1:7860/#results)、[视频](http://127.0.0.1:7860/#video)、[同帧放大](http://127.0.0.1:7860/#motion)或[探索实验](http://127.0.0.1:7860/#study)。依赖安装只需一次，之后可离线运行。若校园服务器已经运行预览，只需 SSH 转发，不必安装本地依赖。

## 结果来源

- 单图来自 [CORNE-Val 联系表](../examples/corne_comparison4.jpg)，表格取 [四种方法统计](../examples/corne_comparison4.json) 的 `mask_conditions.object`（218 对，不混入其他掩码条件）。PSNR 以干净参考图为准，背景改动以输入图为准；改进幅度相对原版 OSOR 计算。
- 视频来自 [PROVE-M](../examples/prove_m/)。以 16 fps 回放 81 帧（编号 0–80）；这是播放帧率，不是推理速度。表格取 [80 段历史评测](../examples/prove_m_summary.json) 中的 `warp_err_edit.mean`、`outside_mae.median`、`tlpips.mean`。41.1% 是相对逐帧 OSOR 的擦除区对齐误差降幅，不是主观闪烁率。
- [M_0017 的帧 60](../examples/prove_m/M_0017_advantage_preview.png) 上排每列宽 456 像素。取各列内同一区域 `x=[393,450), y=[145,179)`，与第 5 列干净参考帧逐通道做绝对差再取均值（RGB 0–255）。该局部仅演示背景保真，不代表整段视频。

### 座椅与告示牌 · M_0006

[同帧放大](http://127.0.0.1:7860/#motion)同时显示输入、逐帧 OSOR（可换全图融合）、Video-OSOR 和同一时刻的干净参考帧。点「播放」以半速循环 16 帧；拖动时间轴，或选中它后用方向键逐帧查看。人消失不代表扶手、支柱和字行得到了正确重建。

局部从[存档视频](../examples/prove_m/M_0006_compare.mp4)解码，四格使用相同坐标、大小和帧号。帧号从 0 开始；各面板去掉上方 33 像素标题，剩余 456 × 223。用输入红色区域选窗，不以结果好坏挑帧：

| 窗口 | 帧号（含端点） | 左上角 (x, y) | 边长 | 观察依据 |
| --- | --- | --- | --- | --- |
| 座椅扶手 | 61–76 | (186, 91) | 128 px | 对比首尾各 3 帧，寻找由遮挡转为露出的区域 |
| 告示牌 | 64–79 | (204, 13) | 128 px | 16 帧中至少 14 帧被遮挡的位置 |
| 可见背景 | 61–76 | (372, 17) | 80 px | 与估计遮挡保持距离、纹理变化丰富的区域 |

「全景」直接取自[原始拼图](../examples/prove_m/M_0006_filmstrip.png)第 4 列的第 60 帧，仅说明场景。它和另外 4 个已展示时刻（0、20、40、80）都不参与下方回填实验的推理和计分。局部图以 PNG 保存原解码像素，不做锐化或补帧。预览不需要解码工具。若要核对全部像素，使用项目环境的 NumPy、Pillow 和 FFmpeg，运行 `python demo/build_replay.py --check`；去掉 `--check` 可重建 4 张图。

**扶手一直被挡着吗？** 只在事后检查时，用干净参考帧跟踪第 68 帧扶手附近的 26 × 26 像素方框。76 帧中，红色估计掩码覆盖方框的比例中位数约 79%，7 帧完全覆盖。两腿之间偶尔能看见一小截，不能据此说扶手从未露出。这个比例针对手选方框，不是扶手的精确遮挡率。参考帧不参与推理或选择回填像素。复核：在上述环境中另装 SciPy，运行 `python demo/audit_armrest.py`。

### 可选探索实验

打开 [邻帧补全](http://localhost:7860/#study) 或在视频统计下方展开「探索实验」。第一组是开发阶段的 M_0017，第二组是留出集中的 M_0004 反例。两组均取自 [同一张对照图](../docs/course/experiments/paired/comparison.png)，未改变图像颜色。裁片用于观看，数值统计的是当帧整张估计掩码内的误差。

这是对压缩回放的事后实验，不会切换默认 Video-OSOR，也不改变上传推理。另 9 段压缩存档共 684 个时间点，661 个非空掩码贡献误差。按横、竖屏实际尺寸解码后，[逐片等权的 MAE](../docs/course/experiments/paired/heldout.json) 从 9.703 降至 9.406，降低 3.06%，未达到预设的 5%；仅 4 段至少改善 1%，少于要求的 5 段。时序残差从 4.071 升至 4.082，M_0038 的 MAE 增大了 7.28%。对照图仅在展开时读取，缺图时保留数值和结论。

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEMO_DEVICE` | `cuda:0` | 推理设备；配合 `CUDA_VISIBLE_DEVICES` 使用 |
| `DEMO_PORT` | `7860` | HTTP 端口 |
| `DEMO_RESOLUTION` | `512` | 输入短边上限 |
| `DEMO_PRELOAD` | `1` | `0` 表示仅预览，不加载模型或运行推理 |

## 文件

```text
demo/
├── audit_armrest.py   # 仅事后跟踪参考帧，检查遮挡比例
├── build_replay.py    # 核对或重建 M_0006 同帧对照图
├── server.py          # FastAPI：静态页、/archive 白名单、推理和样例 API
├── site/
│   ├── index.html     # 展示页
│   ├── style.css      # 视觉系统
│   ├── showcase.css   # 单图与视频对照排版
│   ├── showcase.js    # 联系表切换、同步回放、静图回退
│   ├── motion.js      # 四格同步选帧与局部回放
│   ├── app.js         # compare slider / canvas mask / live demo
│   └── img/           # hero 对比图和结果图
├── app.py             # 早期 Gradio 原型（legacy，不是展示入口）
├── DESIGN.md          # 视觉方向与取舍
└── requirements.txt   # demo 依赖
```

## 依赖

`.venv` 在 `torch` conda 环境基础上创建，复用 torch 2.5.1 + torchvision 0.20.1：

```sh
conda activate torch
python -m venv --system-site-packages .venv
.venv/bin/pip install -r demo/requirements.txt
```

模型与数据放在根目录 `assets/`：

- `assets/sdxl/`：SDXL Inpainting 0.1 fp16
- `assets/osor-phase2.pth`：OSOR-SDXL Phase II 权重
- `assets/corne/`：CORNE-Val 输入、mask 和参考背景

## 使用

1. 页面默认加载 CORNE-Val 示例 `000078`，红色 mask 已经画在吹叶机上。
2. 用红色画笔修改 mask；也可以上传自己的图片。
3. 选择“对比 / 仅 OSOR / 仅 SDXL”，点“运行对比”。
4. 下方两张结果图更新，并显示本次推理耗时。

首次启动会在后台加载两个模型（约 2–3 分钟）；加载完成后在 V100 32GB 上 OSOR 约 2–5 秒，SDXL 约 3–11 秒（取决于输入尺寸）。上方离线指标来自 RTX 5090，和现场 demo 的耗时不是同一套硬件。

## API

| 路径 | 说明 |
| --- | --- |
| `GET /api/status` | 返回 `{osor, sdxl, loading, device, preview}` |
| `GET /api/samples` | 列出已安装且输入图、mask 齐全的示例 ID |
| `POST /api/remove` | multipart：`image`、`mask`、`method`（`osor`/`sdxl`）、`seed`；返回 PNG，耗时在 `X-Seconds` |
| `GET /samples/{id}/shot` | CORNE-Val 输入图 |
| `GET /samples/{id}/mask` | CORNE-Val 物体 mask |

## 设计说明

页面按“contact sheet / 暗房灯箱”处理：浅纸色叙事页，深色 demo 区，红色 grease-pencil mask，结果图直接并排。没有使用渐变、玻璃拟态、嵌套卡片或装饰性动画。详细取舍见 `DESIGN.md`。

## 限制

- 只接入了 SDXL 与 OSOR；ObjectClear 尚未加入实时 demo。
- 单卡顺序推理；`/api/remove` 有推理锁，避免并发请求抢显存。
- mask 只支持画笔，不支持自动分割；这是有意保留的“模拟用户粗略圈选”设置。
