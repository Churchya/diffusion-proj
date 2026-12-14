# Out of the Mask · 技术报告

**[阅读 8 页 A4 报告](report.pdf)** | [LaTeX 源码](report.tex) | [归档数字](numbers.tex) | [探索性回填实验](../experiments/README.md)

报告回答两个问题：单帧擦除的分数为什么提高，以及视频结果为何有时依然出现残影。第 5、6 页比较四种方法。第 7 页用出口标志、车灯和门框区分保留与补全，也展示了一个回填后反而出现黑影的反例。9 段压缩视频的留出检验没有达到预先设定的标准，回填仍是探索性方法。

## 编译

保留相对路径，从项目根目录进入本目录。使用完整 TeX Live 2024 的 XeLaTeX 与 BibTeX；不需要模型、GPU 或联网下载素材。先确认 TeX Live 含有 `ctex`、`fduthesis`（提供 `fudan-name.pdf`）、`fandol`、`tex-gyre`、`adjustbox`、`gbt7714` 和常用数学、图表宏包。

```sh
cd docs/course/report
xelatex -no-shell-escape -halt-on-error report.tex
bibtex report
xelatex -no-shell-escape -halt-on-error report.tex
xelatex -no-shell-escape -halt-on-error report.tex
```

**可选压缩。** XeLaTeX 对多个裁片可能重复嵌入相同大图。仓库中的 PDF 编译后执行了 `python compact.py`（需要 PyMuPDF），合并重复对象，不缩放或重采样图片。脚本要求 A4、6–8 页、内嵌字体，同时核对文本、书签、链接及 144 dpi 下每页渲染像素；只有相同且体积更小时才替换刚生成的 PDF。直接编译不需要 PyMuPDF。

标题与两位作者的显示名在 [report.tex](report.tex) 开头集中设置，未收录学号等个人信息。探索性试验单列在 [diagnostic.tex](diagnostic.tex)，不合并到主结果。报告直接引用以下仓库图像。图幅裁切由 LaTeX 的 PDF 裁剪路径完成，未改写原始像素。

- [单图拼图](../../../examples/corne_comparison4.jpg)，选择第 1、3 行，展示输入和四种方法。
- [车库预览](../../../examples/prove_m/M_0038_advantage_preview.png)与[走廊预览](../../../examples/prove_m/M_0017_advantage_preview.png)，取同一帧各方法对应区域。
- [回填对照图](../experiments/paired/comparison.png)，选取开发案例两行和留出帧退步最显著的一行；每列裁切坐标一致。图 5 的数值按整帧估计掩膜计，不能作为 80 段主表的新成绩。

## 复核数字

在本目录使用 Python 3.10+ 和 Pillow（项目依赖）运行：

```sh
python verify.py
```

脚本只读检查；不运行扩散模型，不下载数据。核对项目[配对清单](../../../assets/corne.tsv)、[单图记录](../../../examples/corne_comparison4.json)与[视频记录](../../../examples/prove_m_summary.json)；由完整精度的均值计算差值和百分比，由配对改善比例还原计数。先检查记录的 SHA-256（文本统一为 LF）。如替换实验，须先核对版本和正文，再更新脚本中归档指纹，最后 `python verify.py --write` 重建表格并重新编译，不能把另一版结果直接沿用到原文。

- 走廊案例用 456 × 256 的每个顶部单元格为坐标系，左上角为原点，包含标题。对半开区间 `[393,450) × [145,179)` 的 57 × 34 个像素逐 RGB 通道求相对最右侧参考帧的平均绝对差，取值范围 0–255。
- [逐帧复核脚本](paired_audit.py) 从 [开发集](../experiments/paired/development.csv) 与 [留出集](../experiments/paired/heldout.csv) 的逐帧 L1 及掩膜像素数重算结果，检查时点划分、跨时间缺口的排除、每片误差与回填比例、退步帧数、事后选例和 7 项判据。两条开发片段共 162 帧，仅作方法设计与示例；其余 9 段每段剔除已见的 5 帧，留下 684 个时点，其中 23 个时点掩膜为空（均在 M_0003），661 个可评分。它们并非 9 个从未看过的新场景。
- [第三阶段的 SATR 与独立合成确认](../experiments/challengers/README.md) 与上面的 V1/V2 取样结果分开。九段压缩存档使用估计掩膜，24 段合成确认使用已知掩膜；均不是重新运行模型。
- [冻结方案](../experiments/STAGE2_PROTOCOL.md) 规定存档、V1、V2 统一按整数 BT.601 把 YUV 转成 RGB。按整段累计像素绝对差除以通道数和掩膜面积，未回填像素也计分，再将各段等权平均。同位置残差变化只取相邻时点的掩膜交集，不是光流误差。图 5 来自这次配对比较，不能与早期 PNG 或另一条 RGB 解码路径混用。
- [开发集门框诊断](../experiments/paired/door.json)：去掉顶部 33 行后，事后选取窗口 `x=47, y=20, w=40, h=100`。在两种方法都能取样的行上测量水平边缘绝对偏差。五个来源帧的中位数分别从 3 像素降为 0；这不是整个画面的误差。
- 表 4 采用[按横竖布局重解码的结果](../experiments/paired/heldout.json)。旧版把三段竖屏混排，相关聚合结果作废。修正后 V2 的 MAE 从 9.703 降至 9.406，但同位置残差略升，车库片段退步，方案不启用。
- 图像与视频主表是 [1e9216e](https://github.com/Churchya/diffusion-proj/commit/1e9216e) 归档实验。[d766ffb](https://github.com/Churchya/diffusion-proj/commit/d766ffb) 修改了视频掩膜与采样；`aa29178` 的部分示例已更新。报告不把旧表当作修订版的新测结果。核对 JSON 不等同于重新跑推理，也不能从汇总表恢复逐片分布。

## 如需重新评测

使用所需版本的独立检出目录，按[主项目说明](../../../README.md)准备模型、子模块、CORNE-Val 数据和 ObjectClear 所需依赖。视频评测另需 [PROVE-M 原始配对视频](https://xiaomi-research.github.io/prove/)、FFmpeg/ffprobe、RAFT-Large 与 LPIPS AlexNet 权重。下列命令从**项目根目录**运行，每次选择新的输出目录：

```sh
python run.py --inspect
python run.py --backend sdxl --limit 0 --output runs/report-sdxl
python run.py --backend objectclear --limit 0 --output runs/report-objectclear
python run.py --backend osor --limit 0 --output runs/report-osor
python eval_corne_enhanced.py --limit 0 --output runs/report-alpha
python eval_prove_m.py --prove-dir assets/prove-bench/PROVE-M --output runs/report-prove
```

视频目录应含 `videos/`、`masks/` 和 `gts/` 三组同名 MP4。图像按 `(mask, sample)` 取交集，视频按 `(video, mode)` 配对核对。仓库的 `make_corne_comparison4.py` 写有旧运行目录名，需先改为本次实际目录，或直接从逐样本 CSV 计算。报告中的归档数字不随这组命令自动改变。

## 版式和资料来源

参考 [huanhongxin 的非官方复旦课程报告模板](https://github.com/huanhongxin/fudan-course-report-template) 的版式，采用 CTeX、动态页眉、三线表和 GB/T 7714 数字顺序文献。针对课程要求的 6–8 页，将封面、摘要与引言合为一页，省去学位论文声明及独立目录页，独立实现 [course-report.sty](course-report.sty)。校名图由 TeX Live 中 [Xiangdong Zeng 的 fduthesis](https://ctan.org/pkg/fduthesis) 提供，不另分发校徽或模板源文件。本版不是学校统一制定的格式。

- [课程说明](../README.md) · [复旦课程仓库 L6](https://github.com/fudan-generative-vision/diffusion-genAI-course/blob/main/slides/L6-Machine-Learning-Frameworks-and-Tools.pdf)
- [OSOR 论文](https://arxiv.org/abs/2606.28094) · [官方代码与权重](https://github.com/Zhouqm-Git/osor) · [CORNE-Val](https://huggingface.co/datasets/QinmingZhou/CORNE-Val)
- [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) · [ObjectClear](https://github.com/zjx0101/ObjectClear) · [ProPainter](https://arxiv.org/abs/2309.03897)
- [HomoGen](https://openaccess.thecvf.com/content/CVPR2025/papers/Ding_HomoGen_Enhanced_Video_Inpainting_via_Homography_Propagation_and_Diffusion_CVPR_2025_paper.pdf) · [RAFT](https://arxiv.org/abs/2003.12039) · [PROVE](https://xiaomi-research.github.io/prove/) · [LPIPS](https://arxiv.org/abs/1801.03924)
