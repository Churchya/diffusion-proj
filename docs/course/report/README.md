# 基于一步扩散与跨帧背景重建的视频物体擦除

谌令涵、刘宇阳 · 复旦大学 · Diffusion Generative AI for Computer Vision and Science

**[技术报告（8 页 A4）](report.pdf)** · [正文](report.tex) · [逐视频数据](../../evaluation/scores.csv) · [分组统计](../../evaluation/summary.json) · [参考文献](references.bib)

报告以直接逐帧调用原版 OSOR 为主对照，在同一份时序预测上关闭和开启背景回填。第 6 页比较全部 80 段与预先指定的 64 段子集，第 7 页展示帆船恢复、地面残影和移动阴影三个同帧案例。页码按 PDF 文件计，含独立封面。

## 模板与编译

本报告在构建时使用 [huanhongxin 的复旦大学课程报告模板](https://github.com/huanhongxin/fudan-course-report-template/tree/96969d971dcac79943a0d13139a47cfa8cd64f5c)，固定到 `96969d971dcac79943a0d13139a47cfa8cd64f5c`。这是社区课程作业模板，不是学校官方表格或学位论文模板。上游说明了填写与编译方法，但未标明通用开源许可，本仓库不随附上游源码或校名、校徽文件。

[准备脚本](prepare_template.py) 核验上游 `report.tex` 的 Git blob，提取导言区和独立课程封面供本地编译，保留 A4 页边距、标题、动态页眉与页码。课程名和成员信息取自 [course-info.tex](course-info.tex)，用[小组信息栏](team.tex)替代单人学号、专业和任课教师字段。摘要与引言同页，短报告不另设目录页。[settings.tex](settings.tex) 指定发行版内字体、数学和作图宏包。校名图由 TeX Live 所附 [fduthesis](https://ctan.org/pkg/fduthesis) 提供，本报告没有使用其学位论文文档类。

需要 Python 3.10+ 和完整 TeX Live（验证环境为 2024 版，XeLaTeX + BibTeX，含 CTeX、Fandol、TeX Gyre、TikZ、gbt7714 和 fduthesis）。在仓库根目录运行：

```sh
cd docs/course/report
python prepare_template.py --fetch
python verify.py
xelatex -no-shell-escape -halt-on-error report.tex
bibtex report
xelatex -no-shell-escape -halt-on-error report.tex
xelatex -no-shell-escape -halt-on-error report.tex
```

只有首次准备模板需要联网。也可将[固定版原文件](https://raw.githubusercontent.com/huanhongxin/fudan-course-report-template/96969d971dcac79943a0d13139a47cfa8cd64f5c/report.tex)另存为 `fdu-source.tex`，用 `python prepare_template.py --source /path/to/fdu-source.tex` 替代上面的 `--fetch`。不要覆盖本目录的正文。生成的 `course-upstream.tex` 仅供本地使用，已被 Git 忽略。其余步骤无需模型、GPU、原始视频或联网。

## 图像来源

图 3 的输入与参考画面裁自 Xiaomi Research 发布的 [PROVE-Bench 公开版](https://huggingface.co/datasets/xiaomi-research/PROVE-Bench/tree/d87b93bd84c5144b6bacd9a6431e16980e064eaf)（PROVE-M，修订号 `d87b93bd84c5144b6bacd9a6431e16980e064eaf`），数据集按 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) 发布。中间三列为本项目在相同输入上的输出。所有画面均按评测分辨率取同一行、同一时刻、同一区域的局部裁片；参考画面只用于评分和展示。文末 PROVE 论文介绍基准设计，实验和图像均以公开数据版本为准。

## 结果如何复核

- [verify.py](verify.py) 核对原始记录指纹、240 条唯一记录、两组样本清单、均值、中位数、配对胜平负、降幅、回填前后的掩膜外指标和 RGB 校验值，以及 15 张案例图。加上 `--bootstrap` 可重算配对差的 95% 区间（需要 NumPy，随机种子 42，按片重采样 2,000 次）。`--write` 重建 [numbers.tex](numbers.tex)，包括图 2 的排序数据。核对归档不等于重新推理。
- [视频协议](../../evaluation/README.md)：[PROVE-M 固定版](https://huggingface.co/datasets/xiaomi-research/PROVE-Bench/tree/d87b93bd84c5144b6bacd9a6431e16980e064eaf)；[原版 OSOR](https://github.com/Zhouqm-Git/osor/tree/d5b68e822996d61aae6ba612e5e9b5a14f576879) 每帧独立调用 `infer`，不同于项目旧的 `vanilla` 包装。时序版使用 [video_osor.py](../../../video_osor.py) 的 `ours`，完整方法在同一份缓存的压缩前 RGB 上运行 [background_atlas.py](../../../background_atlas.py)，对应 `--mode coherent`。掩膜内 MAE 在每段内部按像素汇总，跨帧误差取相邻有效帧对均值，再对视频等权平均。
- 64 段的分组键是 `except_14_and_probe2`，排除编号 1–8、12、13、17、22、38、40、49、67。排除依据是项目此前的开发和查看记录，不代表训练数据完全独立。另去掉 43 号的 63 段结果仅用于事后敏感性分析。图 2 用「对照减完整方法」表示改善；表 3 用「完整方法减对照」给出配对差。
- [图 3 的核验清单](figures/manifest.json) 记录完整 81 帧 RGB 的哈希、实际帧号、目标帧支持情况、裁片位置和文件哈希。每行五列采用相同的原始坐标（左上角为原点，帧号从 0 开始），仅做无损裁切。获取经校验的帧导出目录后，可在本目录执行 `sh figures/extract.sh /absolute/path/to/evidence`，再执行 `python figures/audit.py /absolute/path/to/evidence`（需要 FFmpeg、Pillow、NumPy）。脚本要求每段的 `verified.json`、`f帧号-列名.png` 和掩膜图；逐像素检查裁片并复算 9 个单帧掩膜内 MAE。原始视频、模型和整段 RGB 缓存不入库。
- 单图表来自[既有 CORNE-Val 记录](../../../examples/corne_comparison4.json)，只取 `object` 条件。[配对清单](../../../assets/corne.tsv) 中 `000111` 缺少输入图，四项交集为 218 对。该实验与这次视频评测分开。早期四方法视频存档与九段压缩视频实验仍可用 `python archive_verify.py` 核验（需要 Pillow），不用于本报告的视频主表。

[课程要求](../requirements.md) · [项目演示](../../../demo/README.md) · [单段复跑](../../evaluation/README.md#单段复跑)
