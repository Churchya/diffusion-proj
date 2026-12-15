# Out of the Mask · 研究海报

[打印版 PDF](poster.pdf) · [整页预览](poster.png) · [XeLaTeX 源码](poster.tex) · [逐段评测](../../evaluation/README.md)

![基于一步扩散与跨帧背景重建的视频物体擦除](poster.png)

## 如何读图

先看主图中的帆船和底座，再看左栏的第 0 帧。第 60 帧的行人挡住了帆船，但原视频曾拍到它。Coherent Video-OSOR 将这些背景观测对齐后回填到掩膜内。干净参考帧只用于评分和对照。

图 1、图 3 使用同一帧的同一裁区。表中位置以左上角为原点，帧号从 0 开始。数字对应**该帧整个掩膜内**的 RGB 平均绝对误差，既不是裁区分数，也不是整段均值。

| 片段 | 帧 | 裁区左上角 (x, y) | 宽 × 高 | 逐帧 OSOR | 时序版（无背景回填） | Coherent Video-OSOR |
|---|---:|---:|---:|---:|---:|---:|
| M_0043 帆船 | 60 | 164, 0 | 604 × 424 | 39.83 | 37.25 | 9.75 |
| M_0061 墙边置物架 | 20 | 324, 150 | 284 × 284 | 31.47 | 30.80 | 7.68 |
| M_0053 玩具车 | 40 | 319, 134 | 224 × 224 | 12.93 | 13.04 | 5.50 |

三例是从 64 段子集中选取的改善样例。表 1 比较全部 80 段，以及排除开发和此前查看过的 16 段后余下的 64 段。两组有重叠。表中降幅为 1 减去 Coherent 的均值与逐帧 OSOR 均值之比，图 4 的每个点则按单段计算。掩膜内 MAE 使用 0–255 RGB；跨帧误差使用 0–1 RGB，在外扩 24 像素的编辑区内，根据参考帧光流比较对齐后的相邻输出。

## 数据与来源

- 原始视频帧、掩膜和干净参考帧来自 Xiaomi Research 发布的 [PROVE-Bench / PROVE-M](https://huggingface.co/datasets/xiaomi-research/PROVE-Bench/tree/d87b93bd84c5144b6bacd9a6431e16980e064eaf)，[Apache 2.0](LICENSE-PROVE.txt)。数据论文：[Li et al., ACM MM 2026](https://doi.org/10.1145/3767308.3835747)。课题组按评测分辨率解码、抽帧，使用 LaTeX 统一限定显示区域。图中三列预测为本项目的评测输出。
- 逐帧基线调用 [OSOR 上游代码](https://github.com/Zhouqm-Git/osor/tree/d5b68e822996d61aae6ba612e5e9b5a14f576879)。时序版与最终方法共享同一时序生成结果，只相差[背景回填](../../../background_atlas.py)。[逐段记录](../../evaluation/scores.csv) · [分组汇总](../../evaluation/summary.json) · [图片与原始序列 SHA-256](figures/frames.json)。
- 本海报采用 Anish Athalye 的 [Gemini / beamerposter](https://github.com/anishathalye/gemini/tree/8a8d4d40765d60ff2f2a9b98c7d9211b8ac8b46b)，保留[上游 MIT 许可证](LICENSE-Gemini.md)。主样式沿用上游结构，将字体改为 TeX Live 自带字体。海报使用 TeX Gyre Pagella、Heros 和 Fandol 黑体。
- 版式参考 [CVPR 2026 官方海报建议](https://cvpr.thecvf.com/Conferences/2026/PosterPrinting)、[RetinalDepth 作者海报](https://github.com/gumlau/RetinalDepth-CVPR2026-Poster)、[CVPR 海报规划指南](https://github.com/yunyiliu/cvpr-2026-poster-skill/blob/main/cvpr-2026-poster/SKILL.md) 和 [MIT Communication Lab](https://mitcommlab.mit.edu/be/commkit/poster/)。主图横跨全页，下方三栏分述方法、示例与实验。A1 横向是本课程项目的排版选择，不是会议展板尺寸。

## 修改与核验

在本目录执行以下命令即可离线编译，无需数据集、模型或 GPU。打印选 **A1 横向，841 × 594 mm，实际大小**；A3 校样缩放至 50%。

```sh
xelatex -no-shell-escape -halt-on-error poster.tex
xelatex -no-shell-escape -halt-on-error poster.tex
```

要从仓库中的数据核验并重新生成 PDF 和 PNG，使用 Python 3.10+、Pillow、TeX Live 2024（含 xeCJK、beamerposter、TikZ、Fandol、TeX Gyre）及 Poppler（`pdfinfo`、`pdffonts`、`pdftotext`、`pdftoppm`）：

```sh
python build.py --check-only
python build.py
```

第一条只读：复算 240 条记录的均值、配对胜负、降幅和 80 个散点；核对完整序列摘要与图片哈希；用 3 张二值掩膜、参考帧和方法输出重算 9 个单帧 MAE。第二条重建图表数据、编译两次，检查纸张、字体嵌入、缺字、溢出及 PDF 关键数字，再导出整页预览。`--prepare-only` 仅重建图表数据。
