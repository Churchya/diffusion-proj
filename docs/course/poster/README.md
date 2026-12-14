# Out of the Mask · 学术海报

[**印刷 PDF**](poster.pdf) · [PNG 预览](poster.png) · [可编辑 HTML/SVG](poster.html)

![左侧出口标志的局部保真对照，右侧未恢复灭火器的反例，下方为方法及两组评测](poster.png)

## 怎么看

先看白框。左侧出口标志原本可见，理想的擦除不应改变它。右侧的灭火器被遮挡，结果可以很平滑，却与参考背景不符。两幅图解释了为什么需要分别评估**背景保真、时间一致性和遮挡区还原**。

采用 A1 横版（841 × 594 mm），便于并排放置横、竖视频的同帧对照；这是版式选择，不是课程规定。PDF 是一页，文字、标线、公式和条形图均为矢量内容。打印时选实际大小；A3 校样可缩放至 50%。视频帧保留原始样图的像素信息，小框特意放大以比较原始细节，没有锐化、补帧或生成式超分。PNG 只供预览。

## 数字与图像出处

- **图像**：[CORNE-Val 对照](../../../examples/corne_comparison4.json) 的 `mask_conditions.object`，本项目每种方法评测 218 张输入图（[数据卡](https://huggingface.co/datasets/QinmingZhou/CORNE-Val)标称 219 对，这里按实际汇总，不把 218 当作数据集规模）。全图、物体区 PSNR 均相对配对参考图，背景 MAE 则比较输出与输入，排除物体和附带效果。差值由未舍入的均值计算。
- **视频**：[PROVE-M 汇总](../../../examples/prove_m_summary.json) 的 `vanilla`、`pixel_flow` 和 `ours`；80 段分别汇总，再按视频等权平均。`warp_err_edit` 以参考背景估计光流，对齐相邻输出，在掩码外扩 24 像素的有效区域计算绝对误差。相对逐帧 OSOR，误差下降 41.1%，不是观众感受到的闪烁频率。与 PixelFlow 相比，两者的对齐误差接近，本方法的全图时序感知差异 `tlpips` 更高。具体计算见项目根目录的 `eval_prove_m.py`。
- **版本**：80 段汇总最初收录于 `1e9216e`，早于 `d766ffb` 的时序 α 下限和插值修正。海报将后一次提交附带的两张示意帧与整组统计分开；不能据此推算修正带来的平均变化。
- **出口标志**：[M_0017](../../../examples/prove_m/M_0017_advantage_preview.png)，图中标记 `t=60`。从上排每个 456 像素宽的面板选同一矩形 `x=[393,450), y=[145,179)`（含标题条在内的面板坐标），将各方法与末列参考背景逐通道求平均绝对误差，RGB 范围为 0–255。57 × 34 是事后选择的观察窗口，不能当作全片指标，也不能与上面的 0–1 MAE 直接比较。
- **灭火器**：[M_0038](../../../examples/prove_m/M_0038_advantage_preview.png)，同样取 `t=60`。依次显示原始拼图上排第 1、4、5 列：输入和掩码、Video-OSOR、参考背景。这是本方法未能还原细节的例子，不用于宣称优于其他方法。

### 独立探索：跨帧回填

[9 段留出对照](../experiments/paired/heldout.json)与上方 80 段比较分开。实验用压缩存档和近似掩码，根据可见背景做局部配准，再从其他帧寻找可用于回填的像素。先按视频计算 MAE，再对 9 段取等权平均：存档基线 B 为 21.271，回填方案 V2 为 20.937，按未舍入均值计算，相对下降 1.57%。这不是对 80 段重新推理，也不等于帧间对齐误差下降 1.57%。

预设要求包含两项：平均误差至少降低 5%，且至少 5 段各降低 1% 以上（含 1%）。实测只有 3 段达到后者，因此 **Video-OSOR 未启用该回填步骤**。

## 编辑与重建

直接在本地打开 [poster.html](poster.html)，保留其与 `examples/` 的相对路径。作者行是 `id="authors"` 的文本，插图通过 SVG 的 `viewBox` 原位取景。每个 SVG 单位对应 0.25 mm。没有在线字体、脚本或外部资源请求。

在仓库根目录执行，需要 Python 3.10+ 和 Pillow。完整出图还需要 Chrome、Chromium 或 Edge，以及 PyMuPDF 或 Poppler 命令行工具（`pdfinfo`、`pdftotext`、`pdfimages`、`pdftoppm`）。无需模型、GPU 或下载数据集。

```sh
python docs/course/poster/build.py --check-only
python docs/course/poster/build.py
```

第一条复核样图指纹、白框内的三项误差、归档统计与零起点条形图比例。若同目录树中有 `docs/course/experiments/paired/heldout.json`，还会从逐片记录复算探索项；缺少这份文件时会明确跳过该项。第二条也会执行这些检查，再打印、检查页数、尺寸、图像与中英文文本，从 PDF 生成预览并更新本目录下两份成品。可用 `--browser` 指定浏览器路径。常规环境请使用非 root 账户和默认浏览器沙箱。

中英文字体分别优先使用 Noto Sans CJK SC / 微软雅黑、Liberation Serif / Times New Roman 和 Liberation Sans / Arial，等宽数字使用 Liberation Mono / Consolas。PDF 已嵌入使用的字形，无需另装字体即可阅读。不同系统重建后字距可能略有不同，打印前请检查预览。

## 参考

- Qinming Zhou 等，[OSOR: One-Step Diffusion Inpainting for Effect-Aware Object Removal](https://arxiv.org/abs/2606.28094)；[CORNE-Val](https://huggingface.co/datasets/QinmingZhou/CORNE-Val)。
- Fuhao Li 等，[PROVE: A Perceptual RemOVal cohErence Benchmark for Visual Media](https://arxiv.org/abs/2605.14534)；[PROVE 项目页](https://xiaomi-research.github.io/prove/)。
- 排版参考 Anish Athalye 的 [Gemini 学术海报模板](https://github.com/anishathalye/gemini/blob/master/poster.tex)（MIT）：标题与作者横贯整页，主体按固定栏距对齐，出处置于页脚。海报基于本项目展示页的暖色纸面、深绿和朱红自行排版，未引入模板代码或字体文件。示例帧与数据沿用项目存档，原素材权利归各自权利人所有。
