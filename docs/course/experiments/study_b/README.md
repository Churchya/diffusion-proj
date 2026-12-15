# 被挡住的纹理，能从别帧找回来吗？

这里把**视频消除之后的校正**单独拿出来测。给定带遮挡的视频、允许修改的区域和一版初始填充，算法能否利用其他时刻确实出现过的背景？没有训练或重新运行扩散模型。

[复核数字](#复核数字) · [全部方法与反例](DETAILS.md) · [存档视频实验 A](../challengers/README.md)

## B · 只改变掩码，究竟差多少？

在 32 个独立构造的合成场景上，LWT 的真实目标区 RGB 平均绝对误差如下。每段先合并 17 帧的目标像素，再让各段等权；**越低越好**。三种掩码用的是同一批画面，不能算 96 个独立样本。

| 可修改范围 | 初始填充 → LWT | 相对初始填充：改善 / 持平 / 退步 |
| :-- | --: | --: |
| 精确掩码 | 24.559 → 1.000 | 28 / 4 / 0 |
| 向内收缩 2 像素 | 50.453 → 32.950 | 28 / 4 / 0 |
| 向外扩展 2 像素 | 27.866 → 1.219 | 28 / 4 / 0 |

缩小掩码后，平均有 **37.7%** 的目标像素不允许再改。即使把其余部分全部填对，这些漏标也会贡献 **32.225** 的误差。反过来，扩张后多标区域的误差从 17.487 变为 0.836；单看目标区分数会漏掉对周围背景的影响。

![八种校正方法在三种掩码下的真实目标区误差](figures/error-budget.png)

**LWT 如何判断该不该改？** [Local Witness Transfer](candidates/local_witness.py) 先遮掉标注区域，用其余内容估计背景和局部纹理的运动，再对齐照明。一个位置通常需要来自多个时刻的观测彼此吻合。若仅在一帧露出，还必须在那一帧附近找到至少八个已经获得多帧支持的点。不满足条件就沿用初始填充。**没有改动不等于成功恢复。**

这里选 LWT 讲解，依据是公开开发集上的精确掩码误差，而不是事后在每个场景挑赢家。八条路线的输出均保留，含 [LayerSync](candidates/plane_v09.py)、[分层运动与光照联合校正](candidates/layered_exposure.py)、[时间证据筛选](candidates/temporal_witness.py) 及四个既有参照。

**为什么不能直接把这个结果搬到真实视频？** 这些片段由照片叠放构造，背景采用整数平移。初始结果是空间近邻填充或使用已知相机平移的合成填充，生成时会避开实际遮挡；校正算法只收到带遮挡的画面、所给掩码和初始填充，看不到真实位移、额外的掩码标签或参考图。可重复出现的同一纹理在这种条件下更容易被精确匹配。不同来源文件不等于不同真实拍摄场景。这里不改变 A 的默认选择。

## C · 不再按整像素移动

另用四组纯程序纹理，每组从亚像素平移开始，依次加入局部形变、外溢阴影和硬切。采用空间初始填充时，LWT 在只有平移时的 MAE 为 **18.660 → 15.245**；加入形变和阴影后为 **30.843 → 30.843**。下图固定展示第一组纹理的第 9 帧（从 0 开始）；图内数字仅对应这一组的整段，不是四组平均。在图示这两段中，LWT 都没有修改初始填充，残影还在。

![程序生成的同一组纹理，比较亚像素平移和形变加阴影](figures/procedural.png)

- **已填对的会不会被破坏？** 只在负对照中，把目标区故意填成干净参考。形变加阴影时，LWT 保留了这份正确填充，误差仍为 0。这不计入恢复收益。
- **切镜后还受前一镜头影响吗？** 只替换切镜之前的纹理，确保切镜以后的输入完全相同。四组中，LWT 在切镜后的输出均未发生变化，目标区的平均绝对差为 0。这测的是依赖性，不等于误差变化。

## 复核数字

在仓库根目录运行。第一条只依赖 Python 标准库，按原始整数误差重算场景均值与退步数。第二条还会重算按场景分层的配对区间，检查所有 CSV。均不下载文件，不需要模型、视频或 GPU。

```bash
python -B docs/course/experiments/study_b/quick_audit.py
python -B docs/course/experiments/study_b/study.py verify
```

首轮数值环境：Linux x86-64，Python 3.11.15、NumPy 1.26.4、SciPy 1.15.2、Pillow 11.1.0。源码和数据指纹用于发现版本偏差，不保证所有平台的浮点运算或字体渲染逐字节一致。

```bash
# 只重做 C。输出目录必须不存在，CPU 即可。
python -B docs/course/experiments/study_b/study.py replay --only procedural --out replay-c
# 拥有相同 CORNE 数据时可重做 B 和 C；路径下应有 shot、bg、mask_sam。
python -B docs/course/experiments/study_b/study.py replay --corne assets/corne --out replay-bc
```

- B：[实验设计](STUDY_B.md) · [场景、源文件编号和种子](sources.json) · [分析口径](ANALYSIS.md) · [公开开发集](evidence/validation.csv) · [32 场景结果](evidence/confirmation.csv) · [输入指纹](evidence/confirmation/inputs.json)
- C：[压力测试设计](STRESS.md) · [程序纹理生成器](stress_fixture.py) · [逐条件结果](evidence/procedural.csv)
- 记录：[执行前的源码锁](STUDY_B_LOCK.json) · [执行状态](evidence/status.json) · [逐方法记录与校验值](evidence/checksums.json) · [本地选图规则](ILLUSTRATION.md)

B 不随附第三方照片。具备相应数据和使用权限时，可运行 `python -B docs/course/experiments/study_b/illustrate.py --mode local --corne assets/corne --out ../private-b`，在本地重绘预先约定的两个场景，并核对逐像素来源与首轮预测哈希。请勿将生成目录提交到仓库。
