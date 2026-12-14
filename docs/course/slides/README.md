# Out of the Mask · 一步扩散擦除中的背景保真与跨帧一致性

[放映版 PDF](Out-of-the-Mask.pdf) · [带备注的 PowerPoint](Out-of-the-Mask.pptx) · [十分钟讲稿与答疑](speaker-notes.md)

9 页，16∶9。开场只给出车库里的擦除前后画面，最后再展示同一位置的参考帧：平整的墙上本该有一支灭火器。用这一对照区分「减少背景误改」「减小相邻帧差异」和「还原被遮住的内容」。

## 上台前

- **只放幻灯片**：PDF 保留矢量文字和图表，最适合投影。PowerPoint 把每页作为一张 1920 × 1080 无损图片嵌入，不依赖本机字体。演讲者备注可编辑，改正文请编辑 Beamer 源码。
- **配合网页**：按[展示说明](../../../demo/README.md)启动服务。只看归档时，在已配置环境的仓库根目录运行 `DEMO_PRELOAD=0 .venv/bin/python demo/server.py`。远程服务需先把 7860 端口转发到本机。
- **第 7 页**：预先打开[单图对照](http://127.0.0.1:7860/#results)和[视频回放](http://127.0.0.1:7860/#video)。先选「桌面」，再在车库片段帧号 60 切换「Video-OSOR / 干净参考帧」。网页未就绪则直接放第 7、8 页，不必现场下载模型或运行推理。

## 内容与证据

| 页码 | 内容 | 仓库来源 |
| --- | --- | --- |
| 1、8 | M_0038，帧号 40 与 60：墙边的灭火器 | [抽帧](../../../examples/prove_m/M_0038_filmstrip.png) · [五路对照](../../../examples/prove_m/M_0038_advantage_preview.png) |
| 2、3 | 桌面阴影、卧室拼图，及像素域合成 | [四种单图方法](../../../examples/corne_comparison4.jpg) |
| 4 | CORNE-Val：218 张，只标物体 | [mask_conditions.object](../../../examples/corne_comparison4.json) |
| 5、6 | 背景运动补全及四种时序设置，80 段 | [走廊抽帧](../../../examples/prove_m/M_0017_filmstrip.png) · [历史汇总](../../../examples/prove_m_summary.json) |
| 7 | M_0017，帧号 60，出口灯 | [五路对照](../../../examples/prove_m/M_0017_advantage_preview.png)，首行每列宽 456，列内取 x ∈ [393,450)、y ∈ [145,179) |
| 9 | 独立探索：门框再配准，及 9 段留出检验 | [配对局部](../experiments/paired/comparison.png) · [门框量测](../experiments/paired/door.json) · [留出统计](../experiments/paired/heldout.json) |

- 第 4 页的 4.95 dB 是**全图** PSNR 增量，物体区只有 0.05 dB。方法使用各自的运行精度，耗时取 RTX 5090 的单图中位数。
- 第 6 页对齐误差 `warp_err_edit` 先对视频取均值，再乘 1000 展示。41.1% 为相对逐帧 OSOR 的降幅，不是主观鬼影减少率。背景 MAE 取中位数，tLPIPS 取均值。与全图融合相比，擦除区对齐误差接近，tLPIPS 更高。
- [评测代码](../../../eval_prove_m.py)使用干净参考视频估计**评测**光流；[推理代码](../../../video_osor.py)不使用参考帧。PROVE-M 是项目在 PROVE 配对素材上叠加模拟镜头运动的设置。帧号从 0 起。
- [历史汇总](../../../examples/prove_m_summary.json)早于前景保护补丁 `d766ffb`。第 7 页局部的 RGB MAE（0–255）相对干净参考计算，不与第 6 页相对输入的背景 MAE（0–1）混用。单个样例不能替代新版全量评测。

- 第 9 页是[探索性后处理](../experiments/STAGE2_PROTOCOL.md)，没有重跑扩散模型。左侧取配对图第 2 行的输入局部，再对比同处放大的平移、再配准与干净参考。对每个候选帧，在帧号 60 的门框窗口量测横向绝对偏差中位数，对比整数平移和可见纹理的亚像素再配准。右侧则比较 Video-OSOR 存档与再配准回填：在压缩视频的估计掩码内，先逐片计算相对干净参考的 RGB MAE，再将 9 段等权平均。留出的是时间点，不是独立新场景。按原始横竖布局重解码后，均值降幅为 3.06%，4 段改善至少 1%，未达到进入原始视频验证的门槛；开场车库片段的误差反而升高约 7.28%。因此不把回填作为默认步骤。

## 修改与重建

可编辑母版为 [main.tex](main.tex) 和 [beamerthemeFudanPaper.sty](beamerthemeFudanPaper.sty)。作者在 `\firstauthor`、`\secondauthor` 设置。第 9 页独立在 [closing.tex](closing.tex)，对独立回填实验作结。改动时请同步 [讲稿](speaker-notes.md)第 09 节，并保留演示时限。

需要完整仓库或带图的源码包，保持 `examples/`、`docs/course/slides/` 与 `docs/course/experiments/paired/` 的相对位置。使用含 Beamer、CTeX、TikZ、Fandol 及 TeX Gyre 的 TeX Live。已用 XeLaTeX / TeX Live 2024 构建。生成 PDF 无需 Python。

```sh
cd docs/course/slides
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -jobname=Out-of-the-Mask main.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -jobname=Out-of-the-Mask main.tex
```

在独立 Python 环境中安装 Pillow、PyMuPDF 和 python-pptx 后，可检查表格、局部数字与独立实验，再导出带演讲者备注的放映版。导出前会合并 PDF 内重复的图像资源，校验逐页文字、尺寸和渲染一致后才写回。两个脚本均不访问网络、不运行模型。

```sh
python check_evidence.py
python export_pptx.py
```

## 参考与致谢

- Zhou 等，[OSOR: One-Step Diffusion Inpainting for Effect-Aware Object Removal](https://arxiv.org/abs/2606.28094)；[CORNE-Val](https://huggingface.co/datasets/QinmingZhou/CORNE-Val)。
- Li 等，[PROVE: A Perceptual RemOVal cohErence Benchmark for Visual Media](https://doi.org/10.1145/3767308.3835747)；[项目主页](https://github.com/xiaomi-research/prove)。
- [RAFT](https://arxiv.org/abs/2003.12039) · [ObjectClear](https://github.com/zjx0101/ObjectClear) · [SDXL Inpainting](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1)。
- 主题改编自 Zilong Liang 的非官方 [beamer-fudan](https://github.com/zlliang/beamer-fudan)，保留复旦蓝，重新设计字体、图版与页眉页脚，未使用校徽或原模板水印。[MIT 授权](LICENSE-fudan.md)适用于原主题，不覆盖数据集或样例素材。
