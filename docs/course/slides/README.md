# Out of the Mask · 复旦大学 Beamer 汇报

[演示 PDF](Out-of-the-Mask.pdf) · [PowerPoint 放映版](Out-of-the-Mask.pptx) · [逐页讲稿与答疑](speaker-notes.md)

11 页，16:9。10 分钟汇报，另留 5 分钟答疑。第 9 页展示同位置的效果对比：M_0008 的车灯和 M_0006 的扶手，前者两种回填都有效，后者都未恢复。无网络时可直接放映；不依赖实时推理。第 10 页把历史压缩存档与独立合成检查分开，SATR-G 只是默认关闭的实验选项。

## 模板和源文件

直接使用 [sonnyhcl/beamerthemefdu](https://github.com/sonnyhcl/beamerthemefdu/tree/b71b0c9bab91af3cf7956cb63bd1133eb48be63c) 的复旦大学 Beamer 社区模板，非校方官方发布。上游原版主题 `beamerthemefdu.sty` 与 `resources/{fudan,background}.pdf` 随源码提供，保留 [Apache 2.0 许可](LICENSE-fdu.txt)。校名、校徽权利归原权利人所有。主文件直接调用 `\usetheme{fdu}`，保留原版封面、页眉、页脚和水印。原主题 Git blob：`9f6115ae955c02b47d26df5bff00a2a9c687bbb1`。

[main.tex](main.tex) 与 [closing.tex](closing.tex) 是可编辑母版。图像直接取自仓库 examples 与 demo/site/img，具体出处见讲稿。请从本目录执行（TeX Live 2024，含 ctex、Fandol、adjustbox、booktabs）：

```bash
python check_evidence.py
xelatex -halt-on-error -jobname=Out-of-the-Mask main.tex
xelatex -halt-on-error -jobname=Out-of-the-Mask main.tex
```

PPTX 各页为对应 Beamer 页面 1920 × 1080 图像，不是可逐项编辑的文本框；演讲者备注可独立编辑。修改母版后，可在已提供 Node.js、@oai/artifact-tool 和 Python + PyMuPDF 的环境运行 `node export.mjs` 重新生成放映版及逐页备注。没有该 JS 库时直接放映 PDF 即可。
