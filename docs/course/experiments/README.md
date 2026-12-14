# 出现过的背景，能不能直接找回来？

[最新 SATR-G / SATR-W、方法对照与复现](challengers/README.md) · [第二阶段：局部配准与 9 段留出验证](eval.md)

以下内容保留早期原型的单独结论。

**研究原型，默认关闭。** 车灯曾在别的帧里完整出现，但逐帧修补可能把它当成墙或路面。这个小实验问的是：把视频里确实看见过的像素找回来，是否比继续平滑生成结果有效？

![两组第 60 帧实测对照。上：车灯恢复；下：门框错位。](Video-OSOR-prototype-diagnostic.png)

图取自两张各含五帧的 PNG 对比图，四列等比例放大 3 倍。数字是第 60 帧**整片估计掩膜**内的 RGB 平均绝对误差（MAE，0–255，越低越好），不是只算图中裁片。[逐图数据](frame60.json) · [校验每个像素](check_visible_panel.py)

## 做法

1. 从前后帧挑选近处和远处的参考帧。避开物体及其边缘，在可见背景上用相位相关估计整数平移，再用物体周围的可见区域检查配准质量。
2. 对待填像素，排除越界、被物体或可选副作用掩膜挡住的候选。至少两处可见观测、且至少三分之二通过颜色一致性检查时，取最接近中值的**一处实际 RGB**；否则保留当前 Video-OSOR 结果。
3. 只在目标掩膜内替换。干净参考帧（GT）不参与对齐、选帧或回填，只在结果产生后评分。这是双向离线方法，不用于实时视频。

这是对[背景传播思路（HomoGen，CVPR 2025）](https://openaccess.thecvf.com/content/CVPR2025/papers/Ding_HomoGen_Enhanced_Video_Inpainting_via_Homography_Propagation_and_Diffusion_CVPR_2025_paper.pdf#page=4)的一次简化验证，没有训练新模型，也没有复现该论文的整套方法。

## 换成连续画面，结论还成立吗？

先看仓库中 [11 张五帧 PNG](preview.json)：2 段改善，8 段没有足够证据、保留原样，1 段退步。再选一正一反两例，按[预先固定的规则](VISIBLE_BACKGROUND_PROTOCOL.md)检查各自**全部 81 帧压缩对比视频**，计入所有回退像素。

| 片段 | 存档 MAE → 回填 MAE | 降幅 | 回填比例 | 改善 / 不变 / 退步帧 | 退步超过 1 的帧 |
|---|---:|---:|---:|---:|---:|
| M_0008 | 21.03 → 7.90 | 62.46% | 83.90% | 65 / 0 / 16 | 2 |
| M_0017 | 7.25 → 6.91 | 4.69% | 55.28% | 28 / 38 / 15 | 8 |

**未通过。** 两段都没有改动估计掩膜外的像素，但 M_0017 未达到每段至少下降 10% 的门槛。门框处不同深度的边缘未必共享同一平移；多个参考帧会一致地对错位置。下一步应先用原始视频和二值掩膜验证局部配准，遇到边缘错位则回退，而不是调整这两例的阈值。[连续帧原始误差与覆盖统计](video.json)

限制：两段是根据缩略图挑出的已知案例，不是盲测。仓库版本 `aa291785` 的压缩拼图每格 456×256，统一裁去顶部 33 行文字，用输入的红色覆盖估计掩膜，可能漏标或误标。五帧 PNG 和 81 帧 MP4 可选参考帧不同，不能混用数值。没有重跑扩散模型，不能据此宣称正式 PROVE-M 成绩提升或闪烁减少。

## 复核

在仓库根目录运行。需要 Python、NumPy、Pillow；仅最后一条需要 FFmpeg。实测环境：Python 3.12.7、NumPy 1.26.4、Pillow 10.4.0、FFmpeg 7.1.1。均使用 CPU，不需要模型权重。

```bash
python -B -m unittest discover -s docs/course/experiments -p test_visible_background.py
python -B docs/course/experiments/check_visible_panel.py --examples examples/prove_m
python -B docs/course/experiments/check_visible_background.py --examples examples/prove_m
python -B docs/course/experiments/check_visible_video.py --examples examples/prove_m
```

[单元测试](test_visible_background.py)包含始终遮挡、单一来源、观测冲突、镜头切换和平移。若另有 CORNE 原始照片，可运行 `python -B docs/course/experiments/control_visible_background.py --shot assets/corne/shot`。[该对照](control.json)用照片生成整数平移和移动矩形，只测试能否在理想条件找回可见像素，不评测视频模型。
