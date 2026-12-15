# Demo

课程项目的展示网页 + 实时交互 demo：

- [**单图对照**](http://localhost:7860/#results)：切换四个场景，比较 SDXL、ObjectClear、原版 OSOR、OSOR + Alpha 与干净参考图。
- [**视频回放**](http://localhost:7860/#video)：拖动车库片段的时间轴，切换右侧对照，查看走廊出口灯的同位置原色放大。视频与指标来自仓库归档，不是现场推理或最新代码重跑。
- [**同帧放大**](http://localhost:7860/#motion)：把座椅、告示牌和可见背景分别放大，观察同一时刻的人物擦除与细节丢失。
- [**跨帧回填**](http://127.0.0.1:7860/#recovery)：用同一时间轴检查车灯、消防柜、座椅，切换 Video-OSOR 和早期回填 V2。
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

打开 [单图](http://127.0.0.1:7860/#results)、[视频](http://127.0.0.1:7860/#video)、[同帧放大](http://127.0.0.1:7860/#motion)、[跨帧回填](http://127.0.0.1:7860/#recovery)或[早期实验 V2](http://127.0.0.1:7860/#study)。依赖安装只需一次，之后可离线运行。若校园服务器已经运行预览，只需 SSH 转发，不必安装本地依赖。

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
├── audit_armrest.py   # 仅事后跟踪参考帧，检查遮挡比例
├── build_gallery.py   # 验证预测和图像，生成同步回填画面
├── replay_windows.py  # 只看输入选取窗口
├── check_replay_ui.py # 启动本地预览，检查触屏、键盘和像素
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

首次启动会在后台加载两个模型（约 2–3 分钟）；加载完成后在 V100 32GB 上 OSOR 约 2–5 秒，SDXL 约 3–11 秒（取决于输入尺寸）。上方单图指标来自 RTX 5090，和现场 demo 的耗时不是同一套硬件。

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
