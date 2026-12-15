# 物体与阴影擦除

在 CORNE-Val 上比较普通 SDXL Inpainting 与 ECCV 2026 的 OSOR-SDXL Phase II。实验模拟用户只圈物体或圈得太小的场景，测量物体、阴影或反射的擦除质量以及推理延迟。

**Out of the Mask** · [课程展示与交付材料](docs/course/README.md) · [网页启动与已归档案例](demo/README.md) · [Coherent Video-OSOR 全量评测](docs/evaluation/README.md)

## 克隆项目

获得私有仓库访问权限后，在新的 AutoDL 实例上执行：

```sh
mkdir -p /root/autodl-tmp/clh/code
cd /root/autodl-tmp/clh/code
git clone --recurse-submodules https://github.com/Churchya/diffusion-proj.git osor
```

`upstream/` 子模块固定了实验所用的 OSOR 版本。权重和测试图像按 `assets/` 下的公开下载清单获取。运行脚本使用下文所列的 AutoDL 路径。

## 路径与文件

- 项目根目录为 `/root/autodl-tmp/clh/code/osor`。
- `upstream/` 是 [OSOR 官方仓库](https://github.com/Zhouqm-Git/osor)的检出。推理直接调用其 Phase II 实现。
- `assets/corne/` 包含 [CORNE-Val](https://huggingface.co/datasets/QinmingZhou/CORNE-Val) 的输入、参考背景和两种 mask。
- `assets/sdxl/` 是 [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) 的本地底模。权重按 Diffusers 默认文件名存放。SDXL 基线采用 FP16，OSOR 使用上游推理代码的 BF16。延迟体现各自的运行配置，包含精度差异的影响。
- `assets/osor-phase2.pth` 是作者发布的 [OSOR-SDXL Phase II 权重](https://huggingface.co/QinmingZhou/OSOR)。

## 试跑

使用支持 RTX 5090 的 CUDA 12.8 PyTorch 构建。建议 Python 3.10、torch 2.7.1、torchvision 0.22.1 和 `requirements.txt` 中列出的推理依赖。

```sh
cd /root/autodl-tmp/clh/code/osor
python run.py --inspect

CUDA_VISIBLE_DEVICES=1 python run.py --backend sdxl --limit 8
CUDA_VISIBLE_DEVICES=1 python run.py --backend osor --limit 8
```

先用同一张空闲卡依次运行两组，避免占用差异影响计时。两组使用同样的默认种子和样本顺序，输入短边上限为 512，普通 SDXL 默认走 25 次去噪。OSOR 固定提示词沿用上游配置，两组都用 `Remove the instance of object`。位置为 `upstream/osor-sdxlinpainting/configs/phase2.yaml` 的 `model.fixed_prompt`。首次运行 OSOR 时会把对应文本嵌入缓存在 `assets/prompt-embeds.pt`。

改成 `--limit 0` 可评测全部完整配对。指定 `--masks object effect eroded` 可选择 mask 条件，`--erosion 4` 是在推理分辨率上向内收缩的初始半径，单位为像素。使用 `--lpips` 可额外评估全图 AlexNet LPIPS，首次启用需要对应的预训练权重。

## 展示网页

**Out of the Mask** 展示普通 SDXL Inpainting 与 OSOR-SDXL 的圈外擦除对比。网页支持上传照片、绘制 mask 和并排查看两种方法的输出；需要本地权重才能运行现场推理。只看预生成示例，无需 GPU 或下载数据集：

```sh
python -m pip install fastapi uvicorn python-multipart Pillow
DEMO_PRELOAD=0 python demo/server.py
```

打开 [本地展示页](http://127.0.0.1:7860)，或直接看 [跨帧回填](http://127.0.0.1:7860/#recovery) 的成功与失败例。SATR-G 只在独立后处理实验中评估，不会改变上传推理。其[方法与复现实验](docs/course/experiments/challengers/README.md)可在 CPU 上运行。现场推理与端口转发见 [展示说明](demo/README.md)；主分支的扩展结果见 [四种图像方法对照](examples/corne_comparison4.json) 和 [视频评测](examples/prove_m_summary.json)。

## 评测记录

- 图片按相对路径和文件名配对，只处理输入、目标与两种 mask 都存在的样本。发布目录中若缺文件，`--inspect` 会列出不完整的样本 ID。
- `object` 只标物体，`effect` 覆盖物体及附带效果，`eroded` 对物体 mask 进行腐蚀。腐蚀后没有有效像素的样本单独计数。比较条件间的绝对指标时，从逐图 CSV 中对齐共同样本。
- PSNR 在统一预处理分辨率上对照配对的干净背景。将效果 mask 中扣除原物体的区域单独打分，它可能包含阴影、反射以及其他附带效果。效果 mask 与物体 mask 之外的区域额外记录相对输入的像素误差。
- 单图延迟记录热身后到输出图像生成的耗时，排除保存图片和计算指标的时间。峰值显存以 PyTorch 的分配量计。每次运行写入新的 `runs/` 子目录，包含结果图、配置、逐图 CSV 和汇总 JSON。

论文与完整评测协议见 [OSOR 论文](https://arxiv.org/abs/2606.28094)。

## ObjectClear 专用基线

[ObjectClear（CVPR 2026）官方实现](https://github.com/zjx0101/ObjectClear)固定在 `objectclear-code/UPSTREAM_REVISION` 记录的提交。使用[作者公开的 FP16 权重](https://huggingface.co/jixin0101/ObjectClear)，设置 20 次去噪、guidance 1.0，并保留官方的 attention guided fusion。提示词 `remove the instance of object` 来自官方推理脚本，调用位置在 `run.py` 的 ObjectClear 分支。OpenCV 4.11 只从 `.objectclear-deps/` 加载。

```sh
cd /root/autodl-tmp/clh/code/osor
bash objectclear.sh runs/objectclear-new runs/full-20261209-225331
```

脚本等待权重和 GPU 就绪，先保存 8 张输入的试跑，再运行同一份 218 张图及三种 mask。结果目录中的 `full/comparison3.json` 汇总三个方法，`full/three-methods.csv` 可以按样本配对复查，`full/comparison3.jpg` 展示典型案例。
