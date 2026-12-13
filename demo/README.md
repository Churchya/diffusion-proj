# Demo

课程项目的展示网页 + 实时交互 demo：

- **静态叙事**：任务、问题、两种方法、实验设置、结果、结论与边界、复现信息
- **实时 demo**：上传图片、画笔 mask，运行 OSOR-SDXL 与 SDXL-Inpainting，并排查看结果和耗时

![Demo screenshot](screenshot.jpg)

## 启动

在仓库根目录：

```sh
CUDA_VISIBLE_DEVICES=3 DEMO_DEVICE=cuda:0 .venv/bin/python demo/server.py
```

默认监听 `127.0.0.1:7860`。远程机器上用 VS Code 转发 7860 端口，或 SSH 隧道：

```sh
ssh -L 7860:127.0.0.1:7860 <host>
```

然后打开 `http://localhost:7860`。

只看展示页和随仓库附带的示例，不加载模型或数据集：

```sh
DEMO_PRELOAD=0 .venv/bin/python demo/server.py
```

可用环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DEMO_DEVICE` | `cuda:0` | 推理设备；配合 `CUDA_VISIBLE_DEVICES` 使用 |
| `DEMO_PORT` | `7860` | HTTP 端口 |
| `DEMO_RESOLUTION` | `512` | 输入短边上限 |
| `DEMO_PRELOAD` | `1` | `0` 表示仅预览，不加载模型或运行推理 |

## 文件

```text
demo/
├── server.py          # FastAPI：静态页 + /api/remove + /api/status + /samples
├── site/
│   ├── index.html     # 展示页
│   ├── style.css      # 视觉系统
│   ├── app.js         # compare slider / canvas mask / live demo
│   └── img/           # hero 对比图和结果图
├── app.py             # 早期 Gradio 原型（legacy，不是展示入口）
├── DESIGN.md          # 视觉方向与取舍
└── requirements.txt   # demo 依赖
```

## 依赖

`.venv` 在 `torch` conda 环境基础上创建，复用 torch 2.5.1 + torchvision 0.20.1：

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

1. 页面默认加载 CORNE-Val 示例 `000078`，红色 mask 已经画在吹叶机上。
2. 用红色画笔修改 mask；也可以上传自己的图片。
3. 选择“对比 / 仅 OSOR / 仅 SDXL”，点“运行对比”。
4. 下方两张结果图更新，并显示本次推理耗时。

首次启动会在后台加载两个模型（约 2–3 分钟）；加载完成后在 V100 32GB 上 OSOR 约 2–5 秒，SDXL 约 3–11 秒（取决于输入尺寸）。上方离线指标来自 RTX 5090，和现场 demo 的耗时不是同一套硬件。

## API

| 路径 | 说明 |
| --- | --- |
| `GET /api/status` | 返回 `{osor, sdxl, loading, device, preview}` |
| `GET /api/samples` | 列出已安装且输入图、mask 齐全的示例 ID |
| `POST /api/remove` | multipart：`image`、`mask`、`method`（`osor`/`sdxl`）、`seed`；返回 PNG，耗时在 `X-Seconds` |
| `GET /samples/{id}/shot` | CORNE-Val 输入图 |
| `GET /samples/{id}/mask` | CORNE-Val 物体 mask |

## 设计说明

页面按“contact sheet / 暗房灯箱”处理：浅纸色叙事页，深色 demo 区，红色 grease-pencil mask，结果图直接并排。没有使用渐变、玻璃拟态、嵌套卡片或装饰性动画。详细取舍见 `DESIGN.md`。

## 限制

- 只接入了 SDXL 与 OSOR；ObjectClear 尚未加入实时 demo。
- 单卡顺序推理；`/api/remove` 有推理锁，避免并发请求抢显存。
- mask 只支持画笔，不支持自动分割；这是有意保留的“模拟用户粗略圈选”设置。
