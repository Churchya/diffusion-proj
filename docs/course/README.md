# Out of the Mask

**从单张照片到短视频的物体与阴影擦除**

复旦大学 · Diffusion Generative AI for Computer Vision and Science

Yuyang Liu · Leon (Churchya)

只圈住人，影子能一起消失吗？人走过之后，背后的招牌还能看清吗？我们用 OSOR 预测的软掩码控制哪些像素需要替换，再根据背景的运动对齐相邻帧。

| 材料 | 直接查看 | 修改与复现 |
| :--- | :--- | :--- |
| 课堂汇报 | [PowerPoint](slides/Out-of-the-Mask.pptx) · [PDF](slides/Out-of-the-Mask.pdf) · [讲稿](slides/speaker-notes.md) | [Beamer 源码](slides/) |
| 海报 | [PDF](poster/poster.pdf) | [排版源码](poster/) |
| 技术报告 | [PDF](report/report.pdf) | [LaTeX 源码与参考文献](report/) |
| 项目演示 | [单图对照与视频回放](../../demo/README.md) | [网页和服务端](../../demo/) |

[课程要求与提交清单](requirements.md) · [SATR 方法与复验](experiments/challengers/README.md) · [早期 V2 复核](experiments/eval.md) · [独立合成盲测与压力测试](experiments/study_b/README.md) · [M17 对齐误差诊断](experiments/m17-alignment/README.md) · [项目说明](../../README.md)

## 课堂演示

按[启动说明](../../demo/README.md)配置好环境，在仓库根目录运行以下命令（Linux）。预览模式读取仓库里的结果，不加载模型。

```sh
DEMO_PRELOAD=0 .venv/bin/python demo/server.py
```

1. 打开[单图对照](http://127.0.0.1:7860/#results)，先看物体和阴影，再看背景上的字。切换原版 OSOR 与 OSOR + Alpha，判断改进发生在哪里。
2. 打开[视频回放](http://127.0.0.1:7860/#video)，对照同一时刻的逐帧结果与 Video-OSOR。暂停后检查人物边缘的残影，再看走廊出口灯。五路原片的最后一列是干净参考帧，不能当成方法输出。
3. 打开[跨帧回填](http://127.0.0.1:7860/#recovery)。先看车灯在同一裁片里恢复了什么，再看仍然缺失的扶手。M_0005 的两段回放来自同一个镜头，分别展示改善和退化。右侧干净参考帧只用于离线评测。
4. 无法启动服务时，直接打开[单图对照原图](../../examples/corne_comparison4.jpg)、[车库视频](../../examples/prove_m/M_0038_advantage.mp4)和[走廊静帧](../../examples/prove_m/M_0017_advantage_preview.png)。

## 如何读实验结果

- **单图** · [CORNE-Val，218 对图像](../../examples/corne_comparison4.json)。只圈物体时，OSOR + Alpha 相比原版 OSOR，全图 PSNR 从 28.22 提至 33.17 dB，物体区却只从 22.83 提至 22.88 dB。这两项要分开看，不能把全图的提升都归因于物体擦得更干净。
- **视频** · [PROVE-M，80 段视频](../../examples/prove_m_summary.json)。相比逐帧 OSOR，Video-OSOR 的擦除区平均对齐误差降低 41.1%。它衡量对齐后相邻帧的差异，不能直接换算成肉眼看到的闪烁。与全图融合相比，Video-OSOR 的对齐误差相近，背景改动更小，但时序感知误差（tLPIPS）更高。

上述两组数字来自仓库中的历史评测。**SATR-G 是单独的探索性后处理**：九段压缩存档中，估计遮罩内的 RGB 平均绝对误差从 9.703 降至 8.489（12.51%）。另有按素材来源隔离的 24 段合成确认，已知遮罩内的误差为 V2 7.559、SATR-G 3.404。两组都不能替代在原始视频上重跑模型；移动阴影和缺失遮罩仍会造成错误，默认 Video-OSOR 不变。见[复现记录](experiments/challengers/README.md)。
