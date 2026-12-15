# Out of the Mask：复旦大学 Beamer 课程汇报

**基于一步扩散与跨帧背景重建的视频物体擦除**

刘宇阳、谌令涵

[演示 PDF](Out-of-the-Mask.pdf) · [PowerPoint 放映版](Out-of-the-Mask.pptx) · [逐页讲稿与答疑](speaker-notes.md)

共 12 页，16:9，10 分钟汇报，另留 5 分钟答疑。PDF 和 PPTX 均可离线放映。PowerPoint 中每页是一张 1920 × 1080 的 Beamer 渲染图，演讲者备注可直接编辑。要修改正文、表格或插图，请编辑 [main.tex](main.tex) 和 [closing.tex](closing.tex)。

## 讲解顺序

- 第 2 至 5 页：从单图擦除出发，介绍像素合成、相邻帧对齐和多帧背景回填。
- 第 6 至 8 页：M_0043 帆船，同一帧同一区域对照。比较原版 OSOR 与 Coherent Video-OSOR 在全部 80 段和其中固定 64 段上的结果。
- 第 9 至 11 页：只在消融中引入时序版（无背景回填）。M_0076 展示回填引入的残影，M_0058 展示跨帧误差下降、像素误差却上升的反例。

## 证据与模板

图像实验来自 [CORNE-Val 汇总](../../../examples/corne_comparison4.json)。第 4 页只使用 M_0017 的输入行。新对照图取自 [PROVE-M 配对评测](../../evaluation/README.md) 的编码前 RGB 帧，帧索引从 0 开始。TeX 在相同坐标裁剪各方法的原始 PNG。图下的指标均按整段视频计算。完整方法在已保存的时序输出上按原参数回放背景回填，整段 RGB 的 SHA-256 与 [逐段分数](../../evaluation/scores.csv) 一致。[清单](frames/manifest.json) 记录整段输出与各张 PNG 的独立校验值。

主文件通过 `\usetheme{fdu}` 直接加载 [sonnyhcl/beamerthemefdu](https://github.com/sonnyhcl/beamerthemefdu/tree/b71b0c9bab91af3cf7956cb63bd1133eb48be63c) 的社区模板，非校方官方发布。原版 `beamerthemefdu.sty`、`resources/fudan.pdf`、`resources/background.pdf` 及 [Apache 2.0 许可](LICENSE-fdu.txt) 均随源码保留。校名、校徽权利归原权利人所有。检查脚本核对这四个文件的上游 Git 对象哈希。

## 在本目录重建

以下命令使用 Python 3 和 TeX Live（含 XeLaTeX、ctex、Fandol、booktabs、adjustbox）。保留仓库中的 `examples/` 与 `docs/evaluation/` 相对路径。

```bash
python check_evidence.py
xelatex -halt-on-error -jobname=Out-of-the-Mask main.tex
xelatex -halt-on-error -jobname=Out-of-the-Mask main.tex
```

重建放映版还需 Node.js、`@oai/artifact-tool`、PyMuPDF 和 Pillow。可用环境变量 `PYTHON` 指定解释器。最后一条命令逐页对比放映图与 PDF 像素，并核对备注、时间轴和来源。

```bash
node export.mjs
python check_evidence.py --export
```
