# 项目更新说明（图片保真修复 + 短视频效应擦除）

这份文档用尽量直白的话，说明我们在已有图片预实验之后**新增做了什么、为什么这么做、每个文件干什么用，以及目前的实验结果**。

---

## 一、一句话总结：OSOR 是什么？我们比原版多做了什么？

- **原本的 OSOR（One-Step Object Removal）**：是一个**单张图片**擦除模型。传统扩散擦除要连跑 20–50 步去噪（很慢），而且只擦用户画的掩码内部（人擦掉了，地上的阴影和反光留在原地）；OSOR 用“**1 步去噪（快约 8 倍）+ 多挂一个 Alpha 头自动往外找阴影/反光**”，一次就把图片里的物体和圈外阴影一起擦掉。
- **我们做的事（零训练，不改模型权重，两层推进）**：
  1. **先把单图消除的短板修好**：原版只在潜空间混合后整图过 VAE 解码（还带随机采样），导致本来不该动的干净背景被悄悄改坏；我们把编码改成确定性输出，直接用 OSOR 自带的软效应图（Alpha）在**像素域**锁死背景。
  2. **再把单图模型扩展成视频消除（Video-OSOR）**：利用光流做**背景光流补全**，再对齐单步初始噪声、双向平滑前后帧的 Alpha 效应图，并**只在效应区内部**把上一帧干净背景融进来——背景处开关为 0 绝不糊图，同时把擦除区闪烁砍掉 41%。

### 和原版 OSOR 的三大核心区别（答辩速记）

| 维度 | 原版 OSOR（单图逐帧） | 我们改后（Video-OSOR，零训练） |
| :--- | :--- | :--- |
| **① 背景怎么处理** | 只在潜空间混合，整图过带随机采样的 VAE 解码 → 干净背景漂移（图掉 3.45 dB，视频全屏闪） | 确定性编码 + **像素域 Alpha 开关**直通原图背景 → 图片 **+4.95 dB**、背景误差降 **43 倍**，视频背景 0 闪烁 |
| **② 视频帧间联系** | 逐帧失忆：每帧独立抽新噪声、独立预测 Alpha → 擦除区纹理乱跳、阴影边缘忽隐忽现 | **背景光流补全**（替换物体内前景光流）+ **方差保持噪声对齐** + **Alpha 双向时序平滑** → 纹理连贯、阴影边界稳 |
| **③ 压低擦除区闪烁** | 无跨帧复用（闪烁重）；若用传统全图光流平均又会把整片背景融糊 | **仅在 Alpha 效应区内做光流融合**（背景处开关为 0 完全不动）→ 擦除区闪烁降 **41%**，背景比全图融合干净 **3.5 倍** |

> **配套交互式图解**（下载仓库后用浏览器直接打开，支持左右方向键分步翻页）：
> - 零基础看懂 OSOR：[docs/osor_basics.html](docs/osor_basics.html)
> - 原版与改后三大区别对照：[docs/diff_compare.html](docs/diff_compare.html)
> - Video-OSOR 五步原理动画：[docs/video_osor.html](docs/video_osor.html)

---

## 二、为什么要这么改？（从之前 CORNE-Val 实验里挖出来的真问题）

在之前跑完的 CORNE-Val（218 张图）对比里，其实藏着一个很关键的现象：
- **看擦除区**：OSOR 比 ObjectClear 明显更强（物体区 PSNR 高 1.6~2.3 dB，阴影/反光区高 1.0~1.5 dB），而且快 8 倍（`0.17s` vs `1.35s`）。
- **看全图和背景**：OSOR 的全图 PSNR 反而比 ObjectClear **低了约 3.4 dB**，背景误改（`outside_mae`）更是 ObjectClear 的 **3 倍多**。

查了 OSOR 源码后原因很直接：它只在压缩后的潜空间（latent space）里把生成图和原图混合，最后把**整张图**过一遍 SDXL VAE 解码，而且编码时还带随机采样。结果就是：**哪怕背景根本没被遮挡，每过一次 VAE 也会有损漂移**。单张图里只是掉 3 dB，放到视频里就是整片背景每帧都在抖。

---

## 三、两个改动具体怎么工作？

### 改动 1：确定性 VAE + OSOR 软 Alpha 像素域保真（约 15 行代码，零超参）
- **确定性编码**：把 `vae.encode(...).latent_dist.sample()` 改成 `.mode()`，消除同帧重复编解码的随机抖动。
- **像素域 Alpha 融合**：OSOR Phase II 本来就会额外输出一张软蒙版 $\hat{\alpha}$（标出“物体 + 阴影 + 反光”在哪，真正不该动的背景处数值约等于 `0.0005`）。我们把它双线性放大到原图尺寸，只把 $\hat{\alpha}$ 覆盖的区域换成 OSOR 的生成结果，其余背景直接保留原图像素：
  $$x_{\text{out}} = \text{Up}(\hat{\alpha}) \odot \hat{x}_{\text{dec}} + (1 - \text{Up}(\hat{\alpha})) \odot x_{\text{orig}}$$
- **效果**：不加任何需要调的阈值，耗时几乎不变（`0.17s → 0.18s`），图片端全图 PSNR 直接暴涨约 **+5 dB**，背景误差降了 **40 多倍**；视频端直接根除背景闪烁。

### 改动 2：面向一步扩散的视频时序稳定（背景光流补全 + 噪声/Alpha/效应区对齐）
先用 PyTorch 自带的 **RAFT** 光流算出相邻帧镜头怎么移动，并做一步**背景光流补全**（把移动物体内部的光流替换成由背景拟合出的镜头运动，防止擦出的背景纹理跟着移动的人一起漂）。然后做三件轻量的事：
1. **单步噪声光流对齐（Warped Noise）**：把上一帧潜空间的初始噪声按背景光流对齐到当前帧，再与少量新噪声按方差守恒混合，让单步去噪在擦除区生成的纹理更连贯。
2. **效应图双向时序平滑（Temporal Alpha）**：把前后两帧预测的 $\hat{\alpha}_{t-1}, \hat{\alpha}_{t+1}$ 对齐到当前帧做平滑，让阴影/反光的擦除边界不再忽大忽小。
3. **仅限效应区内的光流融合（Alpha-Scoped Flow Fusion）**：只在稳定后的 $\bar{\alpha}_t$ 覆盖区域内把上一帧已经擦干净的结果按背景光流融合进来，**背景区域（$\bar{\alpha}_t \approx 0$）完全不动**。
   - 对比“传统全图光流融合（`pixel_flow`）”：传统做法会对整张画面做平均，虽然能降闪烁，但会把本来清晰的高频背景越融越糊（LPIPS 明显变差）；我们把融合严格限制在 OSOR 预测的效应区内部，**既保住了全图清晰度，又把闪烁压得比传统方法更低**。

---

## 四、实验结果汇总

### 1. 图片端：CORNE-Val（218 张配对图 × 3 种掩码，已完成全量评测）

| 掩码条件 | 方法 | 全图 PSNR ↑ | 物体区 PSNR ↑ | 阴影/反光区 PSNR ↑ | 背景误改 MAE ↓ | 单图耗时 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **object（仅物体）** | SDXL Inpainting (25步) | 16.13 | 10.11 | 12.80 | 0.14119 | 1.13 s |
| | ObjectClear (20步) | 31.67 | 21.14 | 22.54 | 0.00572 | 1.36 s |
| | OSOR Phase II（原版 1步） | 28.22 | 22.83 | 23.58 | 0.01799 | **0.17 s** |
| | **OSOR + Alpha 像素保真（改动1）** | **33.17** | **22.88** | **23.83** | **0.00042** | **0.18 s** |
| **effect（含阴影）** | ObjectClear (20步) | 31.68 | 21.32 | 22.58 | 0.00621 | 1.34 s |
| | OSOR Phase II（原版 1步） | 28.39 | 22.87 | 24.08 | 0.01783 | **0.17 s** |
| | **OSOR + Alpha 像素保真（改动1）** | **33.38** | **22.92** | **24.31** | **0.00027** | **0.18 s** |
| **eroded（腐蚀残缺）** | ObjectClear (20步) | 31.02 | 20.06 | 21.89 | 0.00573 | 1.35 s |
| | OSOR Phase II（原版 1步） | 28.11 | 22.35 | 23.34 | 0.01798 | **0.17 s** |
| | **OSOR + Alpha 像素保真（改动1）** | **32.94** | **22.36** | **23.66** | **0.00039** | **0.18 s** |

**一句话结论**：加上改动 1 后，OSOR 在保持 **7.5× 速度优势**和**更强去阴影能力**的同时，全图 PSNR 暴涨 **+4.8 ~ +5.0 dB**，背景误改降了 **43~67 倍**，所有指标全部反超 ObjectClear。

---

### 2. 视频端：PROVE-M（80 段真实配对视频 × 81 帧，已完成全量评测）

评测对比 4 个递进版本（全部使用相同的 OSOR 权重和种子，时序闪烁指标使用干净真值视频的独立光流计算，保证公平）：
- `vanilla`：原版 OSOR 逐帧推理；
- `pixel_flow`：传统后处理基线（原版 OSOR + 全图光流加权融合）；
- `mod1_alpha`：仅加改动 1（确定性 VAE + Alpha 像素保真）；
- `ours`：完整方法（改动 1 + 改动 2：背景光流补全 + 噪声对齐 + 双向时序 Alpha 平滑 + 效应区光流融合）。

| 方法（80 段视频 × 81 帧） | 全图 PSNR ↑ | 物体区 PSNR ↑ | 阴影/反光环区 PSNR ↑ | 背景误改 MAE ↓<br>*(均值 / 中位)* | 感知清晰度 LPIPS ↓ | 全图闪烁 $E_{\text{warp}}$ ↓<br>*(×1000，均值 / 中位)* | 擦除区闪烁 $E_{\text{edit}}$ ↓<br>*(×1000，均值 / 中位)* | 感知闪烁 tLPIPS ↓ | 速度 FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla`（原版逐帧 OSOR） | 25.56 | 22.03 | 25.02 | 0.0266 / 0.0131 | 0.1303 | 12.29 / 10.43 | 19.91 / 16.20 | 0.0529 | 4.43 |
| `pixel_flow`（全图光流融合） | 25.92 | **22.46** | 25.36 | 0.0265 / 0.0130 | 0.1389 *(明显变糊)* | **7.64** / 6.27 | 11.77 / 9.73 | **0.0303** | 3.39 |
| `mod1_alpha`（仅改动 1） | 26.17 | 22.09 | 25.27 | 0.0180 / 0.0038 | **0.1234** | 10.30 / 8.42 | 19.08 / 15.61 | 0.0471 | **4.48** |
| **`ours`（完整方法）** | **26.37** | 22.25 *(中位 21.78 最高)* | **25.40** | **0.0175 / 0.0038** | 0.1303 *(不糊背景)* | 7.69 / **6.18** | **11.72 / 9.28** | 0.0392 | 3.53 |

**配对胜率与核心结论（80 段视频逐段对比）**：
1. **相比原版逐帧 `vanilla`**：全图 PSNR 提升 **+0.81 dB**（82.5% 视频更好），物体区 **+0.22 dB**（82.5% 更好），阴影/反光环区 **+0.39 dB**（73.8% 更好）；**100%（80/80）** 的视频降低了背景误改（中位数降 **3.5 倍**）、全图闪烁（**-37.4%**）和擦除区闪烁（**-41.1%**），感知闪烁 `tLPIPS` 降 **-25.9%**。
2. **相比传统全图光流融合 `pixel_flow`**：传统做法靠糊整张背景换取平滑（LPIPS 从 `0.1303` 恶化到 `0.1389`，背景误改几乎没改善）；我们的 `ours` 全图 PSNR 高 **+0.46 dB**，**100%（80/80）** 背景更干净（中位误差降 **3.5 倍**），**80%** 视频画面更清晰（LPIPS 低 `0.0086`），同时擦除区闪烁和全图闪烁中位数都更低，速度也略快（`3.53 vs 3.39 FPS`）。
3. **消融证明两个改动各司其职**：单加 `mod1_alpha` 先把背景保真拉满（零降速，`4.48 FPS`，LPIPS 最锐利）；再加上改动 2 后，擦除区闪烁再暴降 **-38.6%**（100% 变好），且全图、物体区、阴影环区 PSNR 全部继续上涨。

---

## 五、汇报 / Poster / Demo 推荐展示案例

### 1. 强推主打（运动多人 + 圈外巨型动态影子）：`M_0038` & `M_0013`
- **`M_0038`（地下车库强光下走动/下蹲的双人 + 墙上巨大动态黑影）**：[对比视频 M_0038_compare.mp4](examples/prove_m/M_0038_compare.mp4) | [5 帧条图 M_0038_filmstrip.png](examples/prove_m/M_0038_filmstrip.png)
- **`M_0013`（车库强光下踱步双人 + 巨型长影）**：[对比视频 M_0013_compare.mp4](examples/prove_m/M_0013_compare.mp4) | [5 帧条图 M_0013_filmstrip.png](examples/prove_m/M_0013_filmstrip.png)

![M_0038 运动双人与巨型动态阴影擦除对比](examples/prove_m/M_0038_filmstrip.png)

- **最炸裂的展示卖点**：红框掩码**只标了两个来回移动的人，完全没圈墙上和地上那两个巨大漆黑的动态影子**；我们的方法把人和跟着人动的巨型影子一并擦得干干净净，同时把擦除区闪烁直接砍半（`M_0038`：`Ee 10.16 → 5.04`，降 **50%**，全图 PSNR `31.69 dB`；`M_0013`：`Ee 11.38 → 5.90`，降 **48%**，阴影环区 **+1.26 dB**）。

### 2. 日常走廊运动行人 + 瓷砖倒影：`M_0017`
- 对比视频：[examples/prove_m/M_0017_compare.mp4](examples/prove_m/M_0017_compare.mp4) | 5 帧条图：[examples/prove_m/M_0017_filmstrip.png](examples/prove_m/M_0017_filmstrip.png)

![M_0017 走廊行走人物与地砖倒影擦除对比](examples/prove_m/M_0017_filmstrip.png)

- 抱着箱子的行人从走廊左侧一路走到右侧，在反光地砖上留下倒影；`Ours` 将行人与倒影彻底擦除的同时完美保住玻璃窗、展示柜和安全出口牌，全图 PSNR 从 `32.48 → 35.92 dB`（**+3.44 dB**），擦除区闪烁从 `11.47 → 6.46`（**降 44%**）。

### 3. 静止大物体 + 复杂高反光场景：`M_0007`（走廊雨伞） & `M_0002`（小球）
- **`M_0007`（走廊地砖大雨伞 + 倒影阴影）**：[M_0007_compare.mp4](examples/prove_m/M_0007_compare.mp4) | [M_0007_filmstrip.png](examples/prove_m/M_0007_filmstrip.png) — 全图 PSNR `32.02 → 34.45 dB`（**+2.43 dB**），阴影环区 **+1.53 dB**，擦除区闪烁降 **57%**。
- **`M_0002`（走廊小球）**：[M_0002_compare.mp4](examples/prove_m/M_0002_compare.mp4) | [M_0002_filmstrip.png](examples/prove_m/M_0002_filmstrip.png) — 全图 PSNR `34.83 → 41.02 dB`（**+6.19 dB**），擦除区闪烁降 **58%**。

### 4. 开场图片例子：`corne_comparison4.jpg`（4 方法横向对比）

![CORNE-Val 图片端 4 方法对比](examples/corne_comparison4.jpg)

- 普通 SDXL（第 2 列）在原位胡乱生成黑箱子/柱子；ObjectClear（第 3 列）需要 20 步（`1.36 s`）；我们的 **OSOR + Alpha**（第 5 列）只需 1 步（`0.18 s`），既擦净物体和强光阴影，又完整保住满地拼图、相机字样等背景细节。

---

## 六、新增代码文件与前端 Demo 调用说明

| 文件 | 作用 |
| :--- | :--- |
| `osor_enhanced.py` | 封装 OSOR Phase II，提供确定性 VAE、自定义噪声、潜空间/Alpha 访问以及像素域 Alpha 保真接口 |
| `eval_corne_enhanced.py` | 在 CORNE-Val 218 张图上评测改动 1 的完整脚本 |
| `make_corne_comparison4.py` | 汇总 4 种图片方法对比指标 `comparison4.json` 并生成对比图 `comparison4.jpg` |
| `video_osor.py` | 短视频擦除核心引擎（含视频读写、RAFT 光流、背景光流补全、4 种模式与单文件 API） |
| `eval_prove_m.py` | PROVE-M 多卡分片评测与合并脚本，输出指标表、对比 MP4 和 5 帧对比条图 PNG |
| `demo_cli.py` | **给前端 Demo 直接调用的轻量命令行入口**（支持单图和短视频） |

### 给前端 Demo 同学的快速调用方式

```bash
cd /root/autodl-tmp/clh/code/osor

# 1. 单图擦除（输出去物体+去阴影结果，以及可选的效应 Alpha 图）
.conda/bin/python demo_cli.py image \
  --input input.png --mask mask.png --output out.png --alpha-out alpha.png

# 2. 短视频擦除（默认使用完整方法 --mode ours，约 3.5~3.8 FPS @ 512p）
.conda/bin/python demo_cli.py video \
  --input input.mp4 --mask mask.mp4 --output out.mp4 --mode ours
```

也可以在 Python 后端（如 Gradio / FastAPI）里直接常驻显存调用，避免每次请求重新加载模型：
```python
from osor_enhanced import EnhancedOSOR, CompositingConfig
from video_osor import VideoOSORPipeline

# 图片常驻实例
img_engine = EnhancedOSOR(device="cuda:0")
out_pil, alpha_pil = img_engine.remove_image(src_pil, mask_pil, comp=CompositingConfig())

# 视频常驻实例
vid_engine = VideoOSORPipeline(device="cuda:0")
stats = vid_engine.remove_video_file("input.mp4", "mask.mp4", "out.mp4", mode="ours")
```

### 结果与可视化例子（已同步提交到仓库 `examples/`）
- 图片端 4 方法完整数据与对比图：[examples/corne_comparison4.json](examples/corne_comparison4.json)、[examples/corne_comparison4.jpg](examples/corne_comparison4.jpg)
- 视频端全量 80 段汇总数据（初版）：[examples/prove_m_summary.json](examples/prove_m_summary.json)
- 视频端全量 80 段公平批处理加速重测数据（RTX 5090，含 `vanilla` / `ours` / `coherent`）：[examples/prove_m_fast_5090_summary.json](examples/prove_m_fast_5090_summary.json)、[examples/prove_m_fast_5090_scores.csv](examples/prove_m_fast_5090_scores.csv)
- 视频端 8 段展示对比（`M_0001`–`M_0008`，含 2×3 对比视频 `*_compare.mp4` 与 5 帧条图 `*_filmstrip.png`）：`examples/prove_m/`
- 服务器完整原始输出目录（未进 git）：`runs/osor-alpha-full/`、`runs/prove-m-full/`、`runs/prove-m-fast-5090/`

---

## 六、最新更新：Coherent Video-OSOR 推理加速 + 公平同口径全量 80 段重测

在同事合入跨帧背景重建（`--mode coherent` / `background_atlas.py`）之后，我们对整条推理流水线做了 **4 项零质量损失的工程提速**，并给基线 `vanilla` 也加上了**完全等价的 `batch_size=4` 批处理**，保证速度对比绝对公平：

1. **UNet + VAE 统一批处理（`batch_size=4`）**（`osor_enhanced.py`、`video_osor.py`）：
   - `ours` / `coherent` 先顺序算完 81 帧 warped noise（仅 ~20ms），随后 Pass 1 扩散和 Pass 3 VAE 解码均按 `batch_size=4` 并行送入 GPU；
   - `vanilla` / `mod1_alpha` / `pixel_flow` 同样支持 `batch_size=4`，每帧仍使用独立 `seed + t` 随机流，数学等价。
2. **RAFT 光流半分辨率计算（`flow_scale=0.5`, `batch_size=16`）**（`video_osor.py`）：
   - 单段光流耗时从 `3.25s → 1.21s`（提速 2.7×），上采样并按比例缩回原分辨率后几乎无指标损失。
3. **CPU 背景配准与 GPU 扩散异步重叠**（`video_osor.py`）：
   - `coherent` 启动时后台线程同步运行 `background_atlas._register`（约 3s），GPU 扩散跑完时配准已就绪，实现 0 秒额外等待。
4. **背景图集（Atlas）建图 + 逐帧融合全搬到 GPU**（`background_atlas.py`）：
   - 以 PyTorch `grid_sample` + GPU 排序共识 + GPU 4 步等价棋盘腐蚀替换原来的 SciPy 逐像素 CPU 循环，单模块从 `8.29s → 0.56s`（提速 **14.8×**）；CPU 路径保持不变，原有 21 项单元测试全部通过。

### PROVE-M 全量 80 段（及 64 段无偏子集）公平同口径实测（RTX 5090，`batch_size=4`）

| 集合 | 方法（均 `bs=4`） | `MaskMAE` ↓ | `Ee` 闪烁 ↓ | 全图 `PSNR` ↑ | 物体区 `PSNR` ↑ | `LPIPS` ↓ | 平均耗时（81 帧） | 速度 (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **全量 80** | `vanilla` (原版逐帧批处理) | 17.3720 | 0.019873 | 25.57 | 22.04 | 0.1302 | **9.44s** (0.117 s/帧) | **8.59 FPS** |
| **全量 80** | `ours` (时序版) | 16.4913 | 0.011035 | 26.39 | 22.29 | 0.1264 | **11.35s** (0.140 s/帧) | **7.14 FPS** |
| **全量 80** | **`coherent` (完整方法)** | **15.1083** | **0.010447** | **26.63** | **23.48** | **0.1240** | **12.16s** (0.150 s/帧) | **6.68 FPS** |
| **无偏 64** | `vanilla` (原版逐帧批处理) | 17.9369 | 0.020107 | 25.17 | 21.85 | 0.1342 | **9.42s** (0.116 s/帧) | **8.61 FPS** |
| **无偏 64** | `ours` (时序版) | 17.1652 | 0.011308 | 25.80 | 21.99 | 0.1316 | **11.32s** (0.140 s/帧) | **7.16 FPS** |
| **无偏 64** | **`coherent` (完整方法)** | **15.9983** | **0.010932** | **25.99** | **22.93** | **0.1295** | **12.11s** (0.150 s/帧) | **6.70 FPS** |

- **画质零损验证**：相比未加速的 V100 原版全量 80 段（`coherent` `MaskMAE 15.1081`、`PSNR 26.63`、`32 胜 / 44 平 / 4 负`），加速版在全量 80 段上跑出 `MaskMAE 15.1083`（仅差 `0.0002`）、`PSNR 26.63`（完全一致），相对 `ours` 同样保持 **`32 胜 / 44 平 / 4 负`**，相对 `vanilla` 达到 **`63 胜 / 0 平 / 17 负`**，且 **80/80（100%）** 视频的编辑区闪烁 `Ee` 与背景误改 `outside_mae` 均优于 `vanilla`。
- **公平速度收益**：
  - 同卡优化前（均 `bs=1`）：`vanilla` ~16.3s、`ours` ~20.3s、`coherent` ~28.8s（`coherent` 比 `vanilla` 慢 **+77%**）；
  - 同卡优化后（均 `bs=4`）：`vanilla` **9.44s**、`ours` **11.35s**、`coherent` **12.16s**——`coherent` 整体提速 **~2.4×**，相对公平批处理 `vanilla` 的额外开销压缩到仅 **+28.8%**，相对 `ours` 仅多 **+0.81s (+7.1%)**，显存峰值仅 **10.29 GB**。
- **使用方式不变**：`demo_cli.py video --mode coherent ...` 默认自动启用加速（约 **6.7 FPS @ 512p**），无需额外参数。
