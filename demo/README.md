# Demo

课程项目的交互演示：同一张图、同一个 mask，对比 1 步 **OSOR-SDXL** 与 25 步 **SDXL-Inpainting**。

![Demo screenshot](screenshot.jpg)

## 运行

在仓库根目录：

```sh
CUDA_VISIBLE_DEVICES=3 .venv/bin/python demo/app.py
```

默认监听 `0.0.0.0:7860`。远程机器上用 VS Code 转发 7860 端口，或 SSH 隧道：

```sh
ssh -L 7860:127.0.0.1:7860 <host>
```

然后打开 `http://localhost:7860`。

可用环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEMO_DEVICE` | `cuda:0` | 推理设备；配合 `CUDA_VISIBLE_DEVICES` 使用 |
| `DEMO_PORT` | `7860` | Gradio 端口 |
| `DEMO_RESOLUTION` | `512` | 输入短边上限 |

## 依赖

`.venv` 是在 `torch` conda 环境基础上创建的，复用 torch 2.5.1 + torchvision 0.20.1。新增的 demo 依赖见 `demo/requirements.txt`：

```sh
conda activate torch
python -m venv --system-site-packages .venv
.venv/bin/pip install -r demo/requirements.txt
```

模型与数据放在根目录 `assets/`：

- `assets/sdxl/`：SDXL Inpainting 0.1 fp16
- `assets/osor-phase2.pth`：OSOR-SDXL Phase II 权重
- `assets/corne/`：CORNE-Val 输入、mask 和参考背景

## 使用

1. 默认加载 CORNE-Val 示例 `000000`，也可以上传自己的图片或点击下方缩略图换图。
2. 用红色画笔涂抹要擦除的物体。
3. 选择“对比两种方法 / 仅 OSOR / 仅 SDXL”，点“开始对比”。
4. 在下方结果区查看两张图和耗时。

首次启动会在后台预加载两个模型（约 2–3 分钟）；加载完成后在 V100 32GB 上 OSOR 约 3–5 秒，SDXL 约 10–12 秒（992×512）。

## 设计说明

页面按“研究展板 / 实验记录页”处理：浅纸色背景、墨色文字、一个朱红强调色；OSOR 用深绿、SDXL 用中性灰，结果左右对照。没有使用渐变、玻璃拟态、嵌套卡片或装饰性动画。详细取舍见 `demo/DESIGN.md`。

## 当前限制

- 只接入了 SDXL 与 OSOR；ObjectClear 尚未加入 demo。
- 只在本地单卡运行，没有并发队列以外的调度。
- mask 只支持画笔，不支持自动分割；这是有意保留的“模拟用户粗略圈选”设置。
