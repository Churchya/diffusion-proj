# Out of the Mask

**基于一步扩散与跨帧背景重建的视频物体擦除**

复旦大学 · Diffusion Generative AI for Computer Vision and Science

逐帧擦除可能把人身后的帆船一起补成墙。我们把画面先按背景运动对齐，再从其他帧找回可靠的可见背景。固定 OSOR 权重，保留每帧一步去噪。

| 材料 | 直接查看 | 修改与复现 |
| :--- | :--- | :--- |
| 课堂汇报 | [PowerPoint](slides/Out-of-the-Mask.pptx) · [PDF](slides/Out-of-the-Mask.pdf) · [讲稿](slides/speaker-notes.md) | [复旦 Beamer 源码](slides/) |
| 学术海报 | [A1 PDF](poster/poster.pdf) · [PNG](poster/poster.png) | [排版源码](poster/) |
| 技术报告 | [8 页 A4 PDF](report/report.pdf) | [LaTeX 源码与参考文献](report/) |
| 项目演示 | [网页启动与视频回放](../../demo/README.md) | [网页和服务端](../../demo/) |
| 全量评测 | [80 段报告](../evaluation/README.md) · [逐段分数](../evaluation/scores.csv) | [分组汇总](../evaluation/summary.json) |

## 课堂演示

在仓库根目录启动离线预览。Windows PowerShell：

```powershell
python -m pip install fastapi uvicorn python-multipart Pillow
$env:DEMO_PRELOAD='0'
python demo/server.py
```

Linux/macOS 使用相同的 Python 依赖，启动命令为 `DEMO_PRELOAD=0 python demo/server.py`。离线回放不加载模型或权重。

1. 打开[视频对照](http://127.0.0.1:7860/#video)，先看 M_0043：人遮住帆船，逐帧 OSOR 把船的位置补成墙，终版找回帆船和底座的主要结构。干净参考只用于对照和评分。
2. 打开[全量评测](http://127.0.0.1:7860/#evaluation)。与逐帧 OSOR 相比，终版在 80 段上使擦除区 MAE 平均降低 **13.1%**、跨帧对齐误差平均降低 **48.1%**；两者分别有 62、80 段改善。帆船是展示案例，数字来自全量视频。
3. 无法启动服务时，用[海报主图](poster/poster.pdf)或[答辩 PDF](slides/Out-of-the-Mask.pdf)展示同帧对照。若要运行新视频，参考[命令行说明](../../demo/README.md)。

[课程要求与提交清单](requirements.md) · [早期探索记录](experiments/README.md) · [素材归属与许可](../assets/PROVE-Bench-NOTICE.md) · [项目首页](../../README.md)
