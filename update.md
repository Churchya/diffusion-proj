# 项目方法与实验总览（从单图保真到 Coherent Video-OSOR 递进方案）

这份文档用直白易懂的语言，系统梳理我们在冻结 **OSOR Phase II** 一步扩散权重的前提下（**零训练、不改模型权重**），按**三层递进**构建视频物体与附带效应（阴影/反光）擦除框架的完整思路、工程加速方案以及全量实验结果。

---

## 一、整体思路：我们的三阶段递进方案

- **基线：原版 OSOR（`--mode vanilla`）**：原本是一个**单张图片**擦除模型。相比传统 20–50 步扩散模型，它用“1 步去噪 + 软效应 Alpha 头”一次同时擦掉物体和圈外阴影/反光，速度很快；但直接逐帧用到视频上会暴露出**三个层层递进的痛点**：
  1. **背景误改与全屏抖动**：只在潜空间混合后整图过随机 VAE 解码，干净背景每帧都会漂移；
  2. **擦除区剧烈闪烁**：逐帧独立抽噪声、独立预测阴影边界，同一块擦除区前后帧纹理乱跳；
  3. **被遮挡背景靠“猜”失真**：即使时序稳住了，单帧扩散依然看不见其他帧里已经露出来的真实背景，可能“稳定地猜错”（例如把行人背后原本存在的帆船展台一直补成空墙）。

针对这三个痛点，我们设计了**三层递进的完整方案（Stage 1 → Stage 2 → Stage 3）**，每一层专门解决上一层留下的核心瓶颈，并在最后做全链路 GPU 推理加速：

| 递进阶段 | 对应模式 / 名称 | 核心机制 | 解决的核心问题 | 关键量化收益 |
| :--- | :--- | :--- | :--- | :--- |
| **基线** | `vanilla`（原版逐帧 OSOR） | 逐帧独立噪声 + 随机 VAE + 潜空间混合 | 单图去物体与阴影，但视频背景抖、擦除区闪、被遮挡结构靠猜 | PROVE-M 80 段：`MaskMAE 17.37`，`Ee 19.87`，`PSNR 25.57` |
| **Stage 1** | `mod1_alpha`（**单图保真层**） | 确定性 VAE + 像素域 Alpha 效应开关直通原图背景 | 根除干净背景漂移与全屏背景抖动 | CORNE-Val 全图 **+4.95 dB**、背景误改降 **43×**；视频背景误差中位数降 **3.5×** |
| **Stage 2** | `ours`（**Video-OSOR 时序版**） | 在 Stage 1 上增加：背景光流补全 + 方差保持噪声对齐 + 单侧双向 Alpha 平滑 + 效应区内双三次光流融合 | 消除擦除区帧间闪烁、稳住动态阴影边界、不糊干净背景 | PROVE-M 80 段：编辑区闪烁 `Ee` 降 **-44.5%**（80/80 全部改善），全图 PSNR **+0.82 dB** |
| **Stage 3** | `coherent`（**Coherent Video-OSOR 完整版**） | 在 Stage 2 上叠加：**跨帧可见背景图集重建**（多帧仿射配准 + 仅从未被编辑的可见像素多帧共识投票回填）+ **全链路 GPU 加速** | 把“靠猜生成”升级为“优先找回原片真实拍到的背景”，同时把耗时压到接近原版 | 在 Stage 2 基础上 `MaskMAE` 再降 **-8.4%**（相对原版总降 **-13.0%**），物体区 PSNR **+1.44 dB**，RTX 5090 达 **6.68 FPS** |

> **配套交互式图解**（下载仓库后用浏览器直接打开，支持左右方向键分步翻页）：
> - 零基础看懂 OSOR：[docs/osor_basics.html](docs/osor_basics.html)
> - 原版与改后核心区别对照：[docs/diff_compare.html](docs/diff_compare.html)
> - Video-OSOR 原理动画：[docs/video_osor.html](docs/video_osor.html)

---

## 二、三阶段方法拆解（每层具体怎么做）

### Stage 1：单图保真层（`OSOR + Alpha` / `mod1_alpha`）
在前期 CORNE-Val（218 张配对图）评测中我们发现：原版 OSOR 擦除区比 ObjectClear 更强、速度快 8 倍，但全图 PSNR 反而低 3.4 dB、背景误改是 ObjectClear 的 3 倍多。原因在于它只在潜空间混合，再把**整张图**过一遍随机 VAE 解码。
- **确定性编码**：将 `vae.encode(...).latent_dist.sample()` 改为 `.mode()`，消除同帧编解码随机抖动；
- **零超参像素域 Alpha 开关**：直接将 OSOR 自带的软效应蒙版 $\hat{\alpha}$（标出“物体 + 阴影 + 反光”，干净背景处 $\approx 0.0005$）上采样到像素域做合成：
  $$x_{\text{out}} = \text{Up}(\hat{\alpha}) \odot \hat{x}_{\text{dec}} + (1 - \text{Up}(\hat{\alpha})) \odot x_{\text{orig}}$$
- 干净背景几乎 100% 直通原图，耗时基本不变（`0.17s → 0.18s`），单图全图 PSNR 直接暴涨 **+4.95 dB**。

### Stage 2：时序扩散层（`Video-OSOR` / `--mode ours`）
在 Stage 1 保住背景之后，进一步利用 **RAFT** 光流把单图一步扩散扩展为连贯的视频擦除：
1. **背景光流补全**：把移动前景掩码内部的光流替换成由背景拟合出的仿射镜头运动，避免擦出来的背景纹理跟着移动人物一起飘；
2. **方差保持噪声对齐（Warped Noise）**：把上一帧潜空间噪声沿背景光流对齐到当前帧，逐通道重标准化后与少量新噪声按方差守恒混合，使单步去噪生成的纹理在帧间保持连续；
3. **单侧双向 Alpha 时序平滑**：把前后帧的效应图 $\hat{\alpha}_{t-1}, \hat{\alpha}_{t+1}$ 对齐到当前帧做平均，并强制下界 $\bar{\alpha}_t \ge \max(\hat{\alpha}_t, m_t)$——既能补全偶发漏检的阴影边界，又绝不会让快速移动前景（如挥动的手臂）掉到 1.0 以下产生半透明残影；
4. **仅限效应区内的双三次光流融合**：只在 $\bar{\alpha}_t > 0$ 的擦除区域内把上一帧结果沿背景光流融进来，干净背景处开关为 0 绝不糊图。

### Stage 3：跨帧可见背景重建（`Coherent Video-OSOR` / `--mode coherent`）
Stage 2 解决了“闪不闪”，但如果物体经过一个复杂背景（如展柜里的帆船、走廊墙面标识），单靠扩散模型仍然只能凭空脑补。Stage 3 在 Stage 2 的时序扩散结果上，进一步利用**整段视频其他帧里确实露出过的真实像素**：
1. **多帧粗到细仿射配准**：排除前景区域后，用金字塔逆向组合对齐把每帧映射到公共坐标系，自动剔除不可靠或大视差配准帧；
2. **防阴影回灌的可见像素筛选**：只在掩膜及 5 像素光环之外采样，且要求候选像素与 Stage 2 输出相差不超过 12 个色阶（确保不会把已经被 OSOR 擦掉的阴影/倒影重新搬回来）；
3. **多帧共识投票与保守回填**：同一背景位置至少 3 帧（且跨度 $\ge 3$ 帧、超过半数可见观测）颜色一致才写入背景图集（Atlas），且只在存在连续 $8\times 8$ 支持块、整段足够多帧受支持时才以平滑羽化权重回填到掩膜内部；证据不足时自动原样保留 Stage 2 的时序扩散结果，保证安全不崩坏。

### 全链路工程加速（面向所有模式的公平提速）
为了既能流畅支撑前端实时视频 Demo，又能做**完全公平的同口径耗时对比**，我们对所有模式统一做了 4 项零质量损失的 GPU 优化：
1. **统一 UNet + VAE 批处理（`batch_size=4`）**：`ours` / `coherent` 先顺序生成 81 帧 warped noise（仅 ~20ms），再批处理执行扩散与解码；`vanilla` / `mod1_alpha` / `pixel_flow` 同样支持 `batch_size=4` 并保持每帧独立 `seed + t` 随机流，数学等价；
2. **半分辨率 RAFT 光流（`flow_scale=0.5`, `batch_size=16`）**：单段光流从 `3.25s → 1.21s`（提速 2.7×）；
3. **CPU 背景配准与 GPU 扩散异步并行**：`coherent` 启动后在后台线程同步运行 `background_atlas._register`（约 3s），GPU 扩散完成时配准已就绪，实现 0 秒额外等待；
4. **背景图集建图与逐帧融合全搬到 GPU**：以 PyTorch `grid_sample` + GPU 排序共识 + GPU 等价 4 步棋盘腐蚀替换原来的 CPU SciPy 逐像素循环，单模块从 `8.29s → 0.56s`（提速 **14.8×**），CPU 路径完整保留以兼容无卡测试。

---

## 三、实验结果汇总

### 1. 图片端：CORNE-Val（218 张配对图 × 3 种掩码，验证 Stage 1）

| 掩码条件 | 方法 | 全图 PSNR ↑ | 物体区 PSNR ↑ | 阴影/反光区 PSNR ↑ | 背景误改 MAE ↓ | 单图耗时 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **object（仅物体）** | SDXL Inpainting (25步) | 16.13 | 10.11 | 12.80 | 0.14119 | 1.13 s |
| | ObjectClear (20步) | 31.67 | 21.14 | 22.54 | 0.00572 | 1.36 s |
| | 原版 OSOR Phase II (1步) | 28.22 | 22.83 | 23.58 | 0.01799 | **0.17 s** |
| | **Stage 1：OSOR + Alpha 像素保真** | **33.17** | **22.88** | **23.83** | **0.00042** | **0.18 s** |
| **effect（含阴影）** | ObjectClear (20步) | 31.68 | 21.32 | 22.58 | 0.00621 | 1.34 s |
| | 原版 OSOR Phase II (1步) | 28.39 | 22.87 | 24.08 | 0.01783 | **0.17 s** |
| | **Stage 1：OSOR + Alpha 像素保真** | **33.38** | **22.92** | **24.31** | **0.00027** | **0.18 s** |
| **eroded（腐蚀残缺）** | ObjectClear (20步) | 31.02 | 20.06 | 21.89 | 0.00573 | 1.35 s |
| | 原版 OSOR Phase II (1步) | 28.11 | 22.35 | 23.34 | 0.01798 | **0.17 s** |
| | **Stage 1：OSOR + Alpha 像素保真** | **32.94** | **22.36** | **23.66** | **0.00039** | **0.18 s** |

---

### 2. 视频端主表：PROVE-M 全量 80 段 & 无偏 64 段子集（公平同口径 `batch_size=4`，RTX 5090）

全部 80 段视频 × 81 帧（共 6,480 帧，短边 512p），时序误差使用干净参考视频的独立 RAFT 光流（12 iter）计算；并按预定清单排除 16 段开发/查看视频，单独汇总剩余 64 段无偏子集：

| 集合 | 递进方法（均 `bs=4`） | 掩膜内 `MaskMAE` ↓ | 擦除区闪烁 `Ee` ↓ | 全图 `PSNR` ↑ | 物体区 `PSNR` ↑ | `LPIPS` ↓ | 81 帧耗时 | 推理速度 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **全量 80** | 基线：`vanilla`（原版逐帧 OSOR） | 17.3720 | 0.019873 | 25.57 | 22.04 | 0.1302 | **9.44s** (0.117 s/帧) | **8.59 FPS** |
| **全量 80** | **Stage 2：`ours`（Video-OSOR 时序版）** | 16.4913 | 0.011035 | 26.39 | 22.29 | 0.1264 | **11.35s** (0.140 s/帧) | **7.14 FPS** |
| **全量 80** | **Stage 3：`coherent`（Coherent Video-OSOR）** | **15.1083** | **0.010447** | **26.63** | **23.48** | **0.1240** | **12.16s** (0.150 s/帧) | **6.68 FPS** |
| **无偏 64** | 基线：`vanilla`（原版逐帧 OSOR） | 17.9369 | 0.020107 | 25.17 | 21.85 | 0.1342 | **9.42s** (0.116 s/帧) | **8.61 FPS** |
| **无偏 64** | **Stage 2：`ours`（Video-OSOR 时序版）** | 17.1652 | 0.011308 | 25.80 | 21.99 | 0.1316 | **11.32s** (0.140 s/帧) | **7.16 FPS** |
| **无偏 64** | **Stage 3：`coherent`（Coherent Video-OSOR）** | **15.9983** | **0.010932** | **25.99** | **22.93** | **0.1295** | **12.11s** (0.150 s/帧) | **6.70 FPS** |

**递进收益拆解（80 段逐段配对统计）**：
1. **Stage 2（`ours`）相对基线（`vanilla`）**：贡献了绝大部分时序稳定性——编辑区闪烁 `Ee` 骤降 **-44.5%**（80/80 全部下降），全图闪烁降 **-38.6%**，背景误改 `outside_mae` 80/80 全部降低（中位数降 **3.4×**），全图 PSNR 提升 **+0.82 dB**，`MaskMAE` 降 **-5.1%**。
2. **Stage 3（`coherent`）相对 Stage 2（`ours`）**：贡献了大部分被遮挡区域的真实结构恢复——`MaskMAE` 再降 **-8.4%**（相对基线总降 **-13.0%**），物体区 PSNR 暴涨 **+1.19 dB**（相对基线 **+1.44 dB**），全量 **32 胜 / 44 平 / 4 负**（64 段子集 **22 胜 / 38 平 / 4 负**），证据不足的 44 段安全回退到 Stage 2、不乱改背景。
3. **加速零损与公平速度对比**：
   - 与未加速原版 V100 80 段基线（`docs/evaluation/summary.json`：`coherent` `MaskMAE 15.1081`、`PSNR 26.63`、`32/44/4`）完全对齐，`MaskMAE` 仅差 `0.0002`；
   - 同卡优化前（均 `bs=1`）：`vanilla` ~16.3s、`ours` ~20.3s、`coherent` ~28.8s（`coherent` 比原版慢 **+77%**）；
   - 同卡优化后（均 `bs=4`）：`vanilla` **9.44s**、`ours` **11.35s**、`coherent` **12.16s**——`coherent` 整体提速 **~2.4×**，相对公平批处理 `vanilla` 仅多 **+28.8%**，相对 `ours` 仅多 **+0.81s (+7.1%)**，显存峰值仅 **10.29 GB**。

### 3. 中间消融对照（验证 Stage 1 独立贡献 & 对比传统全图光流基线）

在 PROVE-M 80 段初版消融（[examples/prove_m_summary.json](examples/prove_m_summary.json)）中，还对比了传统全图光流平滑基线 `pixel_flow` 与仅开 Stage 1 的 `mod1_alpha`：

| 消融版本（PROVE-M 80 段） | 全图 PSNR ↑ | 阴影/反光环区 PSNR ↑ | 背景误改 MAE ↓ *(中位)* | 感知清晰度 LPIPS ↓ | 擦除区闪烁 `Ee` ↓ *(×1000)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vanilla`（原版逐帧） | 25.56 | 25.02 | 0.0131 | 0.1303 | 19.91 |
| `pixel_flow`（传统全图光流平均） | 25.92 | 25.36 | 0.0130 | 0.1389 *(明显变糊)* | 11.77 |
| **Stage 1：`mod1_alpha`（仅保真层）** | 26.17 | 25.27 | **0.0038** | **0.1234** | 19.08 |
| **Stage 2：`ours`（保真 + 时序扩散）** | **26.39** | **25.41** | **0.0038** | 0.1264 *(不糊背景)* | **11.03** |

结论清晰：传统 `pixel_flow` 靠把整张背景融糊换平滑（LPIPS 恶化到 `0.1389`）；我们分阶段先用 Stage 1 锁死背景（中位误改降 3.5×），再用 Stage 2 仅在效应区内做时序稳定，最后用 Stage 3 跨帧回填真实可见背景，每一步都有明确的消融支撑。

---

## 四、汇报 / Poster / Demo 推荐展示案例

1. **Stage 3 跨帧真实背景找回代表（展柜帆船）：`M_0043`**
   - 行人走过展台，原版 `vanilla` 和 Stage 2 `ours` 都把帆船与底座补成了空墙；Stage 3 `coherent` 从其他帧恢复出帆船、底座与铭牌，`MaskMAE` 从 `32.35 → 29.42 → 12.54`（再降 **57%**），`PSNR` 从 `18.72 → 19.43 → 23.25 dB`（封面图见 [README.md](README.md) 与 [docs/course/report/report.pdf](docs/course/report/report.pdf)）。
2. **Stage 2 + Stage 3 协同代表（走廊行人 + 地砖倒影 + 墙面恢复）：`M_0017`**
   - 对比视频：[examples/prove_m/M_0017_compare.mp4](examples/prove_m/M_0017_compare.mp4) | 条图：[examples/prove_m/M_0017_filmstrip.png](examples/prove_m/M_0017_filmstrip.png)
   - Stage 2 擦净行人与地砖倒影并保住玻璃窗与标志牌（全图 PSNR `32.49 → 35.96 dB`，`Ee 11.42 → 6.30`）；Stage 3 进一步恢复遮挡处真实墙面与门框，全图 PSNR 升至 **`37.38 dB`**、物体区 PSNR 从 `25.96 → 35.66 dB`、`MaskMAE 7.32 → 3.39`、`Ee` 降至 **`4.14`**。
3. **动态多人 + 圈外巨型阴影擦除代表：`M_0038` & `M_0013`**
   - `M_0038`：[M_0038_compare.mp4](examples/prove_m/M_0038_compare.mp4) | [M_0038_filmstrip.png](examples/prove_m/M_0038_filmstrip.png)
   - `M_0013`：[M_0013_compare.mp4](examples/prove_m/M_0013_compare.mp4) | [M_0013_filmstrip.png](examples/prove_m/M_0013_filmstrip.png)
   - 掩码只标了走动的行人、完全没圈墙面与地面的巨大黑影，我们的方法将人与动态阴影一并擦净并把闪烁砍半（`Ee` 降 48%–50%）。
4. **单图 Stage 1 开场对照：`corne_comparison4.jpg`**
   - ![CORNE-Val 图片端 4 方法对比](examples/corne_comparison4.jpg)

---

## 五、代码结构与快速调用

| 文件 | 作用 |
| :--- | :--- |
| `osor_enhanced.py` | 封装 OSOR Phase II，提供确定性 VAE、批处理推理与 Stage 1 像素域 Alpha 保真 |
| `video_osor.py` | 视频擦除核心引擎，支持 `vanilla` / `pixel_flow` / `mod1_alpha`（Stage 1）/ `ours`（Stage 2）/ `coherent`（Stage 3）全模式统一批处理与异步加速 |
| `background_atlas.py` | Stage 3 跨帧仿射配准与可见背景图集共识重建（支持 GPU 14.8× 加速与 CPU 等价路径） |
| `demo_cli.py` | 命令行统一入口（单图 + 短视频，完整版使用 `--mode coherent`） |
| `demo/server.py` & `demo/live_video.py` | Web 演示后端与实时 MP4 上传推理服务 |
| `eval_prove_m.py` | PROVE-M 多卡分片评测与汇总脚本 |
| `test_background_atlas.py`、`test_visible_refine.py` | 21 项 CPU 回归测试 |

```bash
# 单图擦除（Stage 1）
python demo_cli.py image --input input.png --mask mask.png --output out.png --alpha-out alpha.png

# 短视频擦除 · Stage 2（仅时序扩散，约 7.1 FPS @ 512p）
python demo_cli.py video --mode ours --input input.mp4 --mask mask.mp4 --output out_ours.mp4

# 短视频擦除 · Stage 3 完整版（时序扩散 + 跨帧背景重建，约 6.7 FPS @ 512p）
python demo_cli.py video --mode coherent --input input.mp4 --mask mask.mp4 --output out_coherent.mp4
```

### 结果与数据索引
- 图片端 CORNE-Val 完整数据：[examples/corne_comparison4.json](examples/corne_comparison4.json)、[examples/corne_comparison4.jpg](examples/corne_comparison4.jpg)
- 视频端全量 80 段官方锁定评测（V100，用于课程报告与 `docs/course/report/verify.py`）：[docs/evaluation/summary.json](docs/evaluation/summary.json)、[docs/evaluation/scores.csv](docs/evaluation/scores.csv)
- 视频端全量 80 段公平批处理加速重测（RTX 5090，含 `vanilla` / `ours` / `coherent`）：[examples/prove_m_fast_5090_summary.json](examples/prove_m_fast_5090_summary.json)、[examples/prove_m_fast_5090_scores.csv](examples/prove_m_fast_5090_scores.csv)
- 视频端初版 4 模式消融归档：[examples/prove_m_summary.json](examples/prove_m_summary.json) 及 `examples/prove_m/`
