# 展示页设计

**Out of the Mask** · 基于一步扩散与跨帧背景重建的视频物体擦除

第一次打开就是 M_0043 的第 60 帧：原片、原版 OSOR、Coherent Video-OSOR 和干净参考。观众能直接看见被行人挡住的帆船，也能看出右侧船帆没有完全复原。切到第 0 帧，就能找到帆船先前露出的证据。

- **画面优先。** 暖纸底、细分隔线、红色定位线和深绿方法名。标题沿用随包附带的 Fraunces 300 正体与斜体，中文使用系统宋体，控件使用系统黑体。只有单图编辑区使用深色。
- **对照公平。** 每组同一个源文件的六个画面共用时间轴、缩放和裁片位置。首屏无损关键帧和压缩回放分开标明，点按任一画面可在同一时间切换完整图。MAE 永远对应整个视频，不随局部和帧号重算。
- **样例和统计分开。** 前两段展示可见背景回填，后两段展示不回填或回填变差。80 段和排除已看样例后的 64 段都从同一汇总文件读取。旧版 Video-OSOR、SATR-G 和早期 V2 单独折叠，旧锚点可直接进入。
- **可脱机演示。** 在本地启动 FastAPI 后，无需网络或模型即可看评测和回放。标明单图推理与视频 CLI 的区别。播放器不自动播放；离开页面或滚出画面会暂停。
- **窄屏。** 四列切为两行，保留全部对照和原生表单控件。方向键逐帧移动，触屏可拖动；点按打开单格大图，退出可用 Esc 或关闭按钮。核验方式见 [README](README.md)。

标题字体版权为 Copyright 2020 The Fraunces Project Authors (github.com/undercasetype/Fraunces)，沿用 [SIL OFL 1.1](site/fonts/OFL-fraunces.txt)。[Google Fonts 300 正体](https://fonts.gstatic.com/s/fraunces/v40/6NUh8FyLNQOQZAnv9bYEvDiIdE9Ea92uemAk_WBq8U_9v0c2Wa0K7iN7hzFUPJH58nib1603gg7S2nfgRYIc6RujDg.ttf)与[斜体](https://fonts.gstatic.com/s/fraunces/v40/6NVf8FyLNQOQZAnv9ZwNjucMHVn85Ni7emAe9lKqZTnbB-gzTK0K1ChJdt9vIVYX9G37lvd9sPEKsxx664UJf1gVTf7W.ttf)保持原样，不在运行时访问远程字体。
