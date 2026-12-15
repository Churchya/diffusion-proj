# Out of the Mask

**基于一步扩散与跨帧背景重建的视频物体擦除**　·　刘宇阳、谌令涵

网页的 Let’s Try It 提供 Image 和 Video 两个入口。推荐用 Edge 或 Chrome 打开 [视频对照](http://127.0.0.1:7860/#video)，先看第 60 帧，再拖回片头：帆船在行人经过前已出现在画面里。

- [同帧回放](http://127.0.0.1:7860/#video)：切换视频案例，点按画面放大，或在原版 OSOR 与时序版（无背景回填）之间切换。
- [实验结果](http://127.0.0.1:7860/#evaluation)：查看全部 80 段汇总。可下载 [逐段数据](../docs/evaluation/scores.csv)。
- [单图对照](http://127.0.0.1:7860/#results) 和 [单图试用](http://127.0.0.1:7860/#demo)：前者是 CORNE-Val 固定结果，后者需要 GPU 与模型权重才能推理。

![Coherent Video-OSOR 同帧对照](screenshot.jpg)

[查看手机端完整首屏](screenshot-mobile.jpg)

## 离线预览

在仓库根目录运行。首次安装预览依赖，以后可断网使用。无需 CUDA、PyTorch、模型权重或额外视频。

**Windows PowerShell**

```powershell
python -m pip install fastapi uvicorn python-multipart Pillow
$env:DEMO_PRELOAD = '0'
python demo/server.py
```

**Linux / macOS**

```sh
python -m pip install fastapi uvicorn python-multipart Pillow
DEMO_PRELOAD=0 python demo/server.py
```

打开 [127.0.0.1:7860](http://127.0.0.1:7860/)。预览模式关闭模型和上传推理。关键帧、视频、表格和标题字体均由本机提供；不支持 VP9 的浏览器仍可切换无损关键帧。

**现场图片与视频推理**：已安装两套权重和完整推理环境时，使用 `DEMO_PRELOAD=1 DEMO_DEVICE=cuda:0 .venv/bin/python demo/server.py` 启动。在远程机器上演示可用 `ssh -L 7860:127.0.0.1:7860 <host>`，不要把推理端口公开。

### 上传视频，运行 Coherent Video-OSOR

启动前将 `ffmpeg`（含 libx264）和 `ffprobe` 加入 PATH，安装 SciPy，并将 torchvision 的默认 RAFT-Large 权重预先缓存到当前环境的 `torch.hub.get_dir()/checkpoints`。服务不在线下载权重。启动完成后，`/api/status` 中的 `video: true` 表示视频处理已就绪；图片和视频共用 OSOR 模型，同一时刻只执行一个推理任务。

打开 [Video → 视频擦除](http://127.0.0.1:7860/#live-video)，上传原片与逐帧黑白掩码（白色标出目标），或点“使用示例”载入帆船摆件的输入。点“开始擦除”才会实际运行模型。完成后可播放原片和输出，下载不含音轨的 H.264 MP4。下方 CLI 可用于超出网页限制的输入。

- 两个 MP4 的画幅、帧率和帧数必须一致；每个文件最多 16 MiB，2–81 帧，推荐 H.264。短边至少 128 像素、长边不超过 3840 像素，宽高比不超过 3:1。
- 网页端限制短边至 512、长边至 960，向上对齐至 16 的倍数；固定种子 42，逐对计算光流。模型处理预算 10 分钟，在批次和帧之间检查。文件仅在本次请求中使用。
- 示例来自下方 PROVE-M 的 `M_0043` 原片与掩码，每隔一帧取样，缩放至 512 × 288，以 8 fps 编码 41 帧。不含参考视频或现成输出，不能与完整 81 帧的评测数值直接比较。

## 回放来源与核验

取自 [xiaomi-research/PROVE-Bench 公开版](https://huggingface.co/datasets/xiaomi-research/PROVE-Bench/tree/d87b93bd84c5144b6bacd9a6431e16980e064eaf) 的 PROVE-M，修订号 `d87b93bd84c5144b6bacd9a6431e16980e064eaf`，Apache-2.0。数字只描述本项目使用的 80 段，不假设与论文评测子集相同。

| 片段 | 无损展示帧（从 0 计） | 原版 OSOR → 时序版 → Coherent Video-OSOR（整段掩码内 MAE） |
| --- | ---: | ---: |
| M_0043 · 帆船摆件 | 60 | 32.38 → 29.37 → 12.50 |
| M_0053 · 厨房三轮车 | 60 | 11.02 → 10.08 → 4.46 |
| M_0017 · 走廊行人 | 75 | 7.69 → 7.32 → 3.39 |
| M_0058 · 地面残影 | 40 | 6.99 → 10.92 → 10.92 |

样例为评测后挑选的改善与局限，统计结论见 [80 段评测](../docs/evaluation/README.md)。干净参考帧仅供事后比对。画面和数值的来源不同：误差由未编码的完整 RGB 输出计算，不对裁片或压缩视频打分。

- 每组一张无损 WebP 与一段 VP9 WebM。均排成 3 × 2 拼图，上排为输入、原版 OSOR、终版；下排为物体掩码、时序版（无背景回填）、干净参考。点按画面可在同一帧放大核对六路视图。
- 无损原图每格为 912 × 512（竖版 512 × 912），默认看同一位置的 512 × 512 局部。「查看全景」可见完整单帧。视频每格缩至 570 × 320（竖版 320 × 570），一个解码器同步显示 81 帧，16 fps 是回放速率。
- [清单](site/plates/catalog.json) 记录输入、掩码、参考视频、三路完整 RGB 和发布文件的 SHA-256。按帧将原版及无回填时序版的 uint8 RGB 缓存保存到 `RGB/M_0043/{upstream,internal}.npy` 等目录后，可在评测环境用 `python demo/build_coherent.py PROVE-M RGB` 重建。每份数组须含完整的 81 帧。脚本对时序版执行同一背景重建，若任一完整 RGB 摘要与评测 CSV 不同则停止。原始数据和缓存不随网页分发，预览无需此步骤。

## 视频消除：从原片和掩码直接生成结果

准备帧序一致的原视频和二值掩码视频（白色为要去掉的物体）。在已配置 OSOR、RAFT、SciPy 和 FFmpeg/FFprobe 的推理环境中运行：

```sh
python demo_cli.py video --mode coherent --input input.mp4 --mask mask.mp4 --output result.mp4 --seed 42
```

例如，人走过一盏灯时，灯可能只在片尾露出来。整段视频只需处理一次，模型会利用这些帧复原灯的纹理；对始终被挡住的区域，则保留扩散模型的估计。无需干净参考视频、额外训练或中间文件。

```mermaid
flowchart LR
  A[原视频与逐帧掩码] --> B[背景光流与跨帧噪声对齐]
  B --> C[单步扩散与双向效果区域估计]
  C --> D[时序融合]
  A --> E[配准各帧可见背景]
  D --> I[排除已被模型修复的阴影和反射]
  E --> I
  I --> F[多帧颜色一致性检验]
  D --> G[按可信度重建遮挡区]
  F --> G
  G --> H[输出视频]
```

**什么时候用真实背景？** 在未被遮挡的背景上估计相机平移、缩放等仿射运动。物体掩码外也可能有阴影或反射。取样前比较来源帧的原图和时序扩散结果：双线性插值的四个像素中，只要有一个颜色通道相差超过 12（0–255），就不采用这次观测。这样，模型已去掉的墙面人影不会仅因在多帧出现就被当成背景。同一位置需要至少 3 帧颜色相符，占可见观测的至少一半，首尾支持帧相差至少 3 帧。证据可以只来自过去或未来。

有白色掩码的帧中，至少三分之二必须能可靠配准、有相邻帧支持，且各有一块连续的 8×8 像素可信背景。否则整段保留时序扩散结果。重建只改动掩码内有证据的位置，在边缘向内用 4 像素过渡。掩码外仍保留模型对阴影、反射的处理。强视差、动态背景或长期遮挡可能留下残影。

### 消融与测试

- `--mode ours`：只做时序扩散和融合，保留旧脚本的默认行为。
- `--mode ours --visible-refine`：单独测试前后双向光流校正，不是完整方法的必要步骤。
- `--mode coherent`：完整方法，无需叠加校正开关。上述命令使用同一输入和种子即可对照。

```sh
python -m unittest -v test_background_atlas test_visible_refine
```

## 单图和旧版存档来源（不用于终版视频评分）

- 单图来自 [CORNE-Val 联系表](../examples/corne_comparison4.jpg)，表格取 [四种方法统计](../examples/corne_comparison4.json) 的 `mask_conditions.object`（218 对，不混入其他掩码条件）。PSNR 以干净参考图为准，背景改动以输入图为准；改进幅度相对原版 OSOR 计算。
- 早期视频来自 [PROVE-M](../examples/prove_m/)。以 16 fps 回放 81 帧（编号 0–80）；这是播放帧率，不是推理速度。表格取 [80 段历史评测](../examples/prove_m_summary.json) 中的 `warp_err_edit.mean`、`outside_mae.median`、`tlpips.mean`。41.1% 是相对逐帧 OSOR 的擦除区对齐误差降幅，不是主观闪烁率。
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

### 跨帧回填：车灯和扶手

进入[跨帧回填](http://127.0.0.1:7860/#recovery)。四格共用同一帧：输入、Video-OSOR、SATR-G 和离线参考。第二格可切到早期回填 V2。拖动时间轴或用左右键逐帧核对，点击播放以原始帧率的一半循环。

- **车灯（M_0008，开发示例）**：正中的圆灯与支架重新出现。V2 也能补回来，不能用这幅图证明 SATR-G 胜过 V2。
- **消防柜（M_0005）**：前段墙脚的斜边部分恢复，墙上还留着拼接痕迹；后段仍看不清两只灭火器。同一段视频既有改善也有退步。
- **座椅（M_0006）**：误差略降，参考画面里的弧形扶手依然缺失。低误差不等于正确还原结构。

| 场景 | 帧号（从 0 开始） | 裁片左上角 x, y | Video-OSOR | V2 | SATR-G |
| --- | --- | --- | ---: | ---: | ---: |
| 车灯 | 53–68 | 176, 58 | 15.58 | 6.89 | 6.86 |
| 消防柜 · 前段 | 23–38 | 82, 159 | 31.04 | 31.04 | 28.80 |
| 消防柜 · 后段 | 61–76 | 60, 147 | 20.73 | 20.40 | 20.98 |
| 座椅 | 61–76 | 186, 91 | 12.30 | 12.06 | 12.11 |

表中与画面下方的数字都是**连续 16 帧、整块 128 × 128 裁片的 RGB 平均绝对误差**（0–255，越低越好）。位置以切去面板顶部 33 行后的左上角为原点。每个窗口默认显示第 8 帧。九段存档各根据输入遮罩预选两种位置：物体移开处、持续遮挡处，再按相对 Video-OSOR 的整块误差事后挑出改善与退步最大的两处，恰好都在 M_0005。车灯和座椅用于讲解，选例不代表整体。所有坐标、时间和原始数值见[窗口清单](site/img/recovery.json)。

**九段压缩存档的对照**另算：以 M_0008、M_0017 作开发样例，其余九段各保留 76 帧，共 684 帧，其中 661 帧的估计遮罩非空。每段先汇总估计遮罩内全部像素的 RGB 平均绝对误差，再对九段等权平均。遮罩来自红色叠层，可能把真实的红色物体也算进去。这是候选筛选用的存档，既不是新测试集，也没有重跑扩散模型。

- [SATR-G](../docs/course/experiments/challengers/results/guard-archive/result.json)（带置信门控的时序残差校正）对齐其他帧，利用确实露出的背景和稳定的邻帧输出校正残影。估计遮罩内 RGB 平均绝对误差从 9.703 降到 8.489（−12.51%）。相对原结果，6 帧的误差增加超过 1。
- [SATR-W](../docs/course/experiments/challengers/results/illum-archive/result.json)（带光照变化检测的时序残差校正）是独立变体。若多处可见背景同步明暗变化而颜色比例近似不变，就减少回填。平均误差为 8.759（−9.73%），1 帧的误差增加超过 1。移动阴影仍可能被误当作背景。

上方 80 段历史评测和上传图片的实时推理都不包含这一步。参考帧只用于事后核对与计分，不能给算法提供回填像素。

<details>
<summary>核对图像、浏览器和裁片来源</summary>

在项目根目录运行。第一项使用 NumPy、SciPy 和 Pillow 核对 PNG 像素、窗口排序和局部误差；第二项需要预览依赖、Playwright 和 Chromium，自动启动临时本机预览，测试六种屏宽的鼠标、触屏、键盘、方法切换、错误回退和画布像素。可用 `--browser` 指定 Chrome 或 Edge 路径。

```sh
python demo/build_gallery.py --check
python demo/check_replay_ui.py
```

完整重建需先按[实验目录](../docs/course/experiments/)的说明准备依赖。以下命令各自创建新目录，保存完整预测后重建至临时位置，不会替换网页中的成品：

```sh
python docs/course/experiments/challenge.py run guard dev --out guard-dev --save
python docs/course/experiments/challenge.py run guard archive --out guard-archive --save
python docs/course/experiments/challenge.py run v2 dev --out v2-dev --save
python docs/course/experiments/challenge.py run v2 archive --out v2-archive --save
python demo/build_gallery.py --dev guard-dev --archive guard-archive --prior-dev v2-dev --prior-archive v2-archive --output replay-check
```

</details>

### 较早的方案：V2

打开 [邻帧补全](http://localhost:7860/#study) 或在视频统计下方展开「早期实验 V2」。第一组是开发阶段的 M_0017，第二组是存档对照中的 M_0004 反例。两组均取自 [同一张对照图](../docs/course/experiments/paired/comparison.png)，未改变图像颜色。裁片用于观看，数值统计的是当帧整张估计掩码内的误差。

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
├── build_coherent.py # 从基线 RGB 缓存核验和重建终版媒体
├── audit_armrest.py   # 仅事后跟踪参考帧，检查遮挡比例
├── build_gallery.py   # 验证预测和图像，生成同步回填画面
├── replay_windows.py  # 只看输入选取窗口
├── check_replay_ui.py # 启动本地预览，检查触屏、键盘和像素
├── build_replay.py    # 核对或重建 M_0006 同帧对照图
├── live_video.py      # 短片与掩码校验、共享模型推理、MP4 返回
├── server.py          # FastAPI：静态页、/archive 白名单、推理和样例 API
├── site/
│   ├── index.html     # 展示页
│   ├── style.css      # 视觉系统
│   ├── showcase.css   # 单图与视频对照排版
│   ├── showcase.js    # 联系表切换、同步回放、静图回退
│   ├── motion.js      # 四格同步选帧与局部回放
│   ├── coherent.js    # 同帧查看、放大和方法切换
│   ├── live-video.js  # 短视频上传、模型推理与下载
│   ├── coherent.css   # 终版回放与响应式布局
│   ├── plates/        # 四组六路回放、无损关键帧与校验清单
│   ├── fonts/         # Fraunces 300 正斜体与 OFL 许可
│   ├── app.js         # 画笔掩码与单图推理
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

## 现场单图试用

1. 页面默认加载 CORNE-Val 示例 `000078`，红色 mask 已经画在吹叶机上。
2. 用红色画笔修改 mask；也可以上传自己的图片。
3. 选择“对比 / 仅 OSOR / 仅 SDXL”，点“运行对比”。
4. 下方两张结果图更新，并显示本次推理耗时。

首次启动会在后台加载两个模型（约 2–3 分钟）；加载完成后在 V100 32GB 上 OSOR 约 2–5 秒，SDXL 约 3–11 秒（取决于输入尺寸）。上方单图指标来自 RTX 5090，和现场 demo 的耗时不是同一套硬件。

## 网页 API

| 路径 | 说明 |
| --- | --- |
| `GET /api/status` | 返回 `{osor, sdxl, video, loading, device, preview}` |
| `GET /api/samples` | 列出已安装且输入图、mask 齐全的示例 ID |
| `POST /api/remove` | multipart：`image`、`mask`、`method`（`osor`/`sdxl`）、`seed`；返回 PNG，耗时在 `X-Seconds` |
| `POST /api/remove-video` | 请求头 `X-Video-OSOR: 1`，multipart：`video`、`mask`；返回 MP4，帧数和耗时见 `X-Frames`、`X-Seconds` |
| `GET /samples/{id}/shot` | CORNE-Val 输入图 |
| `GET /samples/{id}/mask` | CORNE-Val 物体 mask |

运行 `python -m unittest demo.test_live_video` 可在 CPU 上检查视频上传限制、容器读写和错误处理。测试用替身代替 GPU 模型，需要 FastAPI 测试客户端、NumPy 及含 libx264 的 FFmpeg/FFprobe。

## 设计说明

页面按“contact sheet / 暗房灯箱”处理：纸色背景，图片与视频分栏切换，原片与结果并排。没有使用渐变、玻璃拟态、嵌套卡片或装饰性动画。详细取舍见 `DESIGN.md`。

## 限制

- 图片上传使用 SDXL 或原版 OSOR；视频上传使用 Coherent Video-OSOR。ObjectClear 只在单图对照中展示。
- 单卡顺序推理；图片和视频共享推理锁。另一个任务占用显卡时，视频请求返回 409。
- 图片可手绘掩码，视频需提供逐帧掩码。网页不做自动分割。
