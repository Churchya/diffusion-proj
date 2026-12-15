# Out of the Mask · 学术海报

[打印版 PDF](poster.pdf) · [整页预览](poster.png) · [可编辑 LaTeX](poster.tex) · [课程要求](../requirements.md)

![从一步扩散到跨帧回填：视频擦除能找回被遮挡的背景吗？](poster.png)

## 先看同帧证据

看图 2 四行的第 2 至 5 列：原有 Video-OSOR、亚像素仿射回填 V2、SATR-G、干净参考帧。每行在同一位置原样裁取 128 × 128 像素。参考帧只用于检验，不提供给算法。

| 案例 | 左上角 x, y | 画面（从 0 起） | 计分区间 | Video-OSOR | V2 | SATR-G |
|---|---:|---:|---:|---:|---:|---:|
| M_0008 车灯（开发示例） | 176, 58 | 60 | 53–68 | 15.58 | 6.89 | 6.86 |
| M_0005 墙角 | 82, 159 | 30 | 23–38 | 31.04 | 31.04 | 28.80 |
| M_0005 灭火器 | 60, 147 | 68 | 61–76 | 20.73 | 20.40 | 20.98 |
| M_0006 扶手 | 186, 91 | 68 | 61–76 | 12.30 | 12.06 | 12.11 |

表中 MAE 是连续 16 帧**整块裁片**的平均绝对误差。V2 也能恢复车灯，不能以车灯证明 SATR-G 胜过 V2。两段 M05 窗口是在已固定的候选窗口中按误差变化选取的正反例。

图 3 和表 1 另按九段压缩归档的**估计掩膜内** RGB 通道误差逐段等权。九段用于方案筛选，不是独立测试集。24 段合成对照用已知掩膜和模拟填补，未重新运行扩散模型。见[图像及指标清单](../../../demo/site/img/recovery.json)、[候选比较](../experiments/challengers/README.md)、[方法及局限](../experiments/challengers/SATR_NOTES.md)、[参考文献](../report/references.bib)。

## 模板与版式依据

直接采用 Anish Athalye 的 [Gemini / beamerposter](https://github.com/anishathalye/gemini/tree/8a8d4d40765d60ff2f2a9b98c7d9211b8ac8b46b)，附 [MIT 许可证](LICENSE-Gemini.md)。保留上游页眉、作者栏、分栏、标题分隔线、页脚和色彩主题，主样式仅将 Raleway、Lato 改为 TeX Live 自带的 TeX Gyre Heros。正文在 poster.tex 中配 Fandol 黑体，设置字号和印刷颜色。这是通用研究海报模板，不是复旦官方海报。

按 [MIT EECS Communication Lab 海报指南](https://mitcommlab.mit.edu/eecs/commkit/poster/) 将核心同帧证据放在中央宽栏；左栏为问题、方法与实验设计，右栏列出逐场景结果、局限和文献。A1 横向 841 × 594 mm 是版式选择，不是课程规定。打印选实际大小；A3 校样缩放 50%。插图来自存档，标题、正文、公式、示意图、条形图与表格均为矢量内容。

## 修改与复现

可直接以 XeLaTeX 编译两次，无需 Python、系统字体、浏览器或在线资源。项目中已包含生成图。进入本目录执行：

```sh
xelatex -no-shell-escape -halt-on-error poster.tex
xelatex -no-shell-escape -halt-on-error poster.tex
```

如需核验或重新提取裁片、生成逐段图表、导出 PDF 与 PNG，使用完整仓库、Python 3.10+、Pillow、PyMuPDF、TeX Live 2024（含 xeCJK、Fandol、beamerposter、TikZ 和 TeX Gyre 字体）。在项目根目录执行：

```sh
python docs/course/poster/build.py --check-only
python docs/course/poster/build.py
```

第一条不写文件，核对图册的 RGB 摘要、20 张逐像素裁片、9 段误差及总体降幅。第二条从图册重建 figures，编译两次并核验页数、尺寸、文字、图片数和字体嵌入后导出。更完整的数值复核命令见[实验说明](../experiments/challengers/README.md)。
