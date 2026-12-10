# 物体与阴影擦除

在 CORNE-Val 上比较普通 SDXL Inpainting 与 ECCV 2026 的 OSOR-SDXL Phase II。实验模拟用户只圈物体或圈得太小的场景，测量物体、阴影或反射的擦除质量以及推理延迟。

## 克隆项目

```sh
git clone --recurse-submodules https://github.com/Churchya/diffusion-proj.git
cd diffusion-proj
```

`upstream/` 子模块固定了实验所用的 OSOR 版本。权重和测试图像按 `assets/` 下的公开下载清单获取。下文命令均在仓库根目录执行。

## 目录结构

- `code/`：评测脚本与 vendored 代码。`code/run.py` 负责三种后端的推理和指标记录，`code/report*.py` 负责汇总，`code/objectclear-code/` 是 ObjectClear 官方实现的快照。
- `docs/`：课程要求、选题讨论等项目文档。
- `demo/`：展示网页 + 实时 Demo（FastAPI + 静态前端），支持上传图片、画笔 mask，对比 OSOR 与 SDXL；详见 `demo/README.md`。
- `upstream/`：[OSOR 官方仓库](https://github.com/Zhouqm-Git/osor)的检出。推理直接调用其 Phase II 实现。
- `assets/`：CORNE-Val、SDXL 底模、OSOR 权重和下载清单；大文件不入库。
- `runs/`：每次评测的输出目录，不入库。

## 路径与文件

- 项目根目录为仓库根目录，下文命令均在此执行。
- `assets/corne/` 包含 [CORNE-Val](https://huggingface.co/datasets/QinmingZhou/CORNE-Val) 的输入、参考背景和两种 mask。
- `assets/sdxl/` 是 [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) 的本地底模。权重按 Diffusers 默认文件名存放。SDXL 基线采用 FP16，OSOR 使用上游推理代码的 BF16。延迟体现各自的运行配置，包含精度差异的影响。
- `assets/osor-phase2.pth` 是作者发布的 [OSOR-SDXL Phase II 权重](https://huggingface.co/QinmingZhou/OSOR)。

## 试跑

使用支持 RTX 5090 的 CUDA 12.8 PyTorch 构建。建议 Python 3.10、torch 2.7.1、torchvision 0.22.1 和 `code/requirements.txt` 中列出的推理依赖。

```sh
python code/run.py --inspect

CUDA_VISIBLE_DEVICES=1 python code/run.py --backend sdxl --limit 8
CUDA_VISIBLE_DEVICES=1 python code/run.py --backend osor --limit 8
```

先用同一张空闲卡依次运行两组，避免占用差异影响计时。两组使用同样的默认种子和样本顺序，输入短边上限为 512，普通 SDXL 默认走 25 次去噪。OSOR 固定提示词沿用上游配置，两组都用 `Remove the instance of object`。位置为 `upstream/osor-sdxlinpainting/configs/phase2.yaml` 的 `model.fixed_prompt`。首次运行 OSOR 时会把对应文本嵌入缓存在 `assets/prompt-embeds.pt`。

改成 `--limit 0` 可评测全部完整配对。指定 `--masks object effect eroded` 可选择 mask 条件，`--erosion 4` 是在推理分辨率上向内收缩的初始半径，单位为像素。使用 `--lpips` 可额外评估全图 AlexNet LPIPS，首次启用需要对应的预训练权重。

## 交互 Demo

`demo/server.py` 提供展示网页和实时推理接口：页面包含问题、方法、结果和复现信息；demo 区默认加载一张 CORNE-Val 示例，用画笔圈出物体后，可同时运行 OSOR 与 SDXL 并排查看结果和耗时。

```sh
CUDA_VISIBLE_DEVICES=3 DEMO_DEVICE=cuda:0 .venv/bin/python demo/server.py
```

默认端口 7860；只看静态页面可加 `DEMO_PRELOAD=0`。环境、模型路径和依赖见 `demo/README.md`。

## 评测记录

- 图片按相对路径和文件名配对，只处理输入、目标与两种 mask 都存在的样本。发布目录中若缺文件，`--inspect` 会列出不完整的样本 ID。
- `object` 只标物体，`effect` 覆盖物体及附带效果，`eroded` 对物体 mask 进行腐蚀。腐蚀后没有有效像素的样本单独计数。比较条件间的绝对指标时，从逐图 CSV 中对齐共同样本。
- PSNR 在统一预处理分辨率上对照配对的干净背景。将效果 mask 中扣除原物体的区域单独打分，它可能包含阴影、反射以及其他附带效果。效果 mask 与物体 mask 之外的区域额外记录相对输入的像素误差。
- 单图延迟记录热身后到输出图像生成的耗时，排除保存图片和计算指标的时间。峰值显存以 PyTorch 的分配量计。每次运行写入新的 `runs/` 子目录，包含结果图、配置、逐图 CSV 和汇总 JSON。

论文与完整评测协议见 [OSOR 论文](https://arxiv.org/abs/2606.28094)。

## ObjectClear 专用基线

[ObjectClear（CVPR 2026）官方实现](https://github.com/zjx0101/ObjectClear)固定在 `code/objectclear-code/UPSTREAM_REVISION` 记录的提交。使用[作者公开的 FP16 权重](https://huggingface.co/jixin0101/ObjectClear)，设置 20 次去噪、guidance 1.0，并保留官方的 attention guided fusion。提示词 `remove the instance of object` 来自官方推理脚本，调用位置在 `code/run.py` 的 ObjectClear 分支。OpenCV 4.11 只从 `.objectclear-deps/` 加载。

```sh
bash code/objectclear.sh runs/objectclear-new runs/full-20261209-225331
```

脚本等待权重和 GPU 就绪，先保存 8 张输入的试跑，再运行同一份 218 张图及三种 mask。结果目录中的 `full/comparison3.json` 汇总三个方法，`full/three-methods.csv` 可以按样本配对复查，`full/comparison3.jpg` 展示典型案例。
