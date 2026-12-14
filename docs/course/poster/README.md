# Out of the Mask · 学术海报

[**印刷 PDF**](poster.pdf) · [PNG 预览](poster.png) · [可编辑 HTML/SVG](poster.html)

![车灯局部回填与缺失的座椅扶手，下方分别说明单图处理及视频评测](poster.png)

## 怎么看

对照同一时刻的四幅画面：左边的车灯重新出现，右边的扶手仍然缺失。两处都能降低像素误差，却只有一处找回了明显的结构。可在[网页回放](../../../demo/README.md)中逐帧查看，并把第二格切到早期回填 V2。

A1 横版（841 × 594 mm）是排版选择，不是课程规定。PDF 只有一页，文字、标线、公式和条形图均为矢量内容。打印选实际大小；A3 校样可缩放到 50%。PNG 仅供预览。

## 同帧对照与回填实验

两处均来自仓库的压缩对照视频。剔除各面板顶部的 33 行标题后，以左上角为原点，截取四个同尺寸的 128 × 128 窗口。原色等比放大，不锐化、不生成、不插帧。**图下的数字覆盖连续 16 帧和整个裁片**，不是展示帧单独的分数。

| 场景 | 位置 x, y | 帧号（从 0 开始） | 画面 | 原结果 | SATR-G |
| --- | --- | --- | --- | ---: | ---: |
| [车灯](../../../demo/site/img/recovery-lamp.png) | 176, 58 | 53–68 | 60 | 15.58 | 6.86 |
| [扶手](../../../demo/site/img/recovery-seat.png) | 186, 91 | 61–76 | 68 | 12.30 | 12.11 |

每份回放素材含 16 行、5 列。海报展示第 8 行的第 1、2、4、5 列（输入、Video-OSOR、SATR-G、离线参考）。省略的第 3 列为 V2；其车灯裁片误差 6.89，和 SATR-G 很接近。**车灯是开发示例，不用于证明 SATR-G 胜过 V2。** 详细数值、位置、时间和哈希见[裁片清单](../../../demo/site/img/recovery.json)。

### 为什么整组降幅是 12.51%？

**整组指标不按这两块裁片计算。** M_0008、M_0017 用于开发。其余九段分别去掉已展示的第 0、20、40、60、80 帧，剩下 684 个时刻，661 帧的估计遮罩非空。M_0005、M_0013、M_0038 取竖屏尺寸。逐片汇总估计遮罩内的 RGB 平均绝对误差（0–255，含未改动的像素），再对九段等权平均。用两组未舍入的均值求相对降幅。遮罩按红色叠层估计，可能误计天然红色物体。参考帧只用于事后核对和计分。

- [SATR-G · 带置信门控的时序残差校正](../experiments/challengers/results/guard-archive/result.json)：由 9.703 降至 8.489，降低 12.51%。去掉影响最大的 M_0003 后，降幅为 8.03%。相对 Video-OSOR，6 帧的误差增加超过 1。
- [SATR-W · 带光照变化检测的时序残差校正](../experiments/challengers/results/illum-archive/result.json)：由 9.703 降至 8.759，降低 9.73%。相对 Video-OSOR，1 帧的误差增加超过 1。它是独立变体，不是在 SATR-G 上直接切换开关。

这是反复用于筛选候选方法的压缩存档。它不等于新测试集、原始视频重跑或主观去残影率，也不改变下方的 80 段视频历史评测。

### 单列的合成对照

[24 段合成序列](../experiments/challengers/results/guard-controls.json)使用另一组源图像和已知遮罩，与九段压缩回放分开。每段 13 帧，分别模拟平移、缩放与旋转、分层视差和有限可见性。各场景等权平均，比较 V2（7.56）与 SATR-G（3.40）的已知遮罩内 RGB 平均绝对误差。这些序列使用模拟的初始擦除结果，并非实拍视频上的模型输出。另两段永久遮挡的对照未发生修改，表示拒绝回填，不代表遮挡内容被恢复。

## 历史评测

- **图像**：[CORNE-Val 对照](../../../examples/corne_comparison4.json) 的 `mask_conditions.object`，本项目每种方法评测 218 张输入图（[数据卡](https://huggingface.co/datasets/QinmingZhou/CORNE-Val)标称 219 对，这里按实际汇总，不把 218 当作数据集规模）。全图、物体区 PSNR 均相对配对参考图，背景 MAE 则比较输出与输入，排除物体和附带效果。差值由未舍入的均值计算。
- **视频**：[PROVE-M 汇总](../../../examples/prove_m_summary.json) 的 `vanilla`、`pixel_flow` 和 `ours`；80 段分别汇总，再按视频等权平均。`warp_err_edit` 以参考背景估计光流，对齐相邻输出，在掩码外扩 24 像素的有效区域计算绝对误差。相对逐帧 OSOR，误差下降 41.1%，不是观众感受到的闪烁频率。与 PixelFlow 相比，两者的对齐误差接近，本方法的全图时序感知差异 `tlpips` 更高。具体计算见项目根目录的 `eval_prove_m.py`。
- **版本**：80 段汇总最初收录于 `1e9216e`，早于 `d766ffb` 的时序 α 下限和插值修正。历史评测不包含上述追加回填，不用于衡量修正后的平均变化。

## 编辑与重建

直接在本地打开 [poster.html](poster.html)，保留其与 `demo/site/img/` 的相对路径。作者行是 `id="authors"` 的文本，插图通过 SVG 的 `viewBox` 原位取景。每个 SVG 单位对应 0.25 mm。没有在线字体、脚本或外部资源请求。

在仓库根目录执行，需要 Python 3.10+ 和 Pillow。完整出图还需要 Chrome、Chromium 或 Edge，以及 PyMuPDF 或 Poppler 命令行工具（`pdfinfo`、`pdftotext`、`pdfimages`、`pdftoppm`）。无需模型、GPU 或下载数据集。

```sh
python docs/course/poster/build.py --check-only
python docs/course/poster/build.py
```

第一条核对 RGB 像素指纹、裁片误差、历史统计和零起点条形图比例，再按两组存档实验结果复核九段的均值、帧数、源视频指纹和候选版本。第二条也会执行这些检查，再打印、检查页数、尺寸、图像与中英文文本，从 PDF 生成预览并更新本目录下两份成品。可用 `--browser` 指定浏览器路径。常规环境请使用非 root 账户和默认浏览器沙箱。

中英文字体分别优先使用 Noto Sans CJK SC / 微软雅黑、Liberation Serif / Times New Roman 和 Liberation Sans / Arial，等宽数字使用 Liberation Mono / Consolas。PDF 已嵌入使用的字形，无需另装字体即可阅读。不同系统重建后字距可能略有不同，打印前请检查预览。

## 参考

- Qinming Zhou 等，[OSOR: One-Step Diffusion Inpainting for Effect-Aware Object Removal](https://arxiv.org/abs/2606.28094)；[CORNE-Val](https://huggingface.co/datasets/QinmingZhou/CORNE-Val)。
- Fuhao Li 等，[PROVE: A Perceptual RemOVal cohErence Benchmark for Visual Media](https://arxiv.org/abs/2605.14534)；[PROVE 项目页](https://xiaomi-research.github.io/prove/)。
- 排版参考 Anish Athalye 的 [Gemini 学术海报模板](https://github.com/anishathalye/gemini/blob/master/poster.tex)（MIT）：标题与作者横贯整页，主体按固定栏距对齐，出处置于页脚。海报基于本项目展示页的暖色纸面、深绿和朱红自行排版，未引入模板代码或字体文件。示例帧与数据沿用项目存档，原素材权利归各自权利人所有。
