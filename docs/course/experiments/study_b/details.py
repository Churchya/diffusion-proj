"""Regenerate the readable appendix from the two numeric CSVs."""
import argparse
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
DISPLAY = dict(v2="V2", guard="SATR-G", illum="SATR-W", w2="W2", lwt="LWT",
               leb="LEB", layersync="LayerSync", temporal="Temporal witness")
CONDITIONS = ("pan","deform","shadow","cut")


def read(folder,name):
    with (folder/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def num(value,digits=3):
    if value is None or value=="":
        return "—"
    v=float(value)
    if v and abs(v)<.5 * 10**-digits:
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def build(folder):
    b = read(folder,"confirmation.csv")
    c = read(folder,"procedural.csv")
    scores = {(r["method"],r["mode"],r["group"]):r for r in b}
    stress = {(r["method"],r["test"],r["condition"]):r for r in c}
    methods = list(DISPLAY)
    lines = []
    text=lines.append
    def table(labels,rows):
        lines.append("| "+" | ".join(labels)+" |")
        lines.append("| :-- |"+" --: |"*(len(labels)-1))
        for row in rows:
            if len(row)!=len(labels):
                raise ValueError("Bad table width")
            lines.append("| "+" | ".join(str(x) for x in row)+" |")
        lines.append("")
    def q(m,mode="exact",group="all"):
        return scores[m,mode,group]
    def rate(m,mode,key):
        return num(q(m,mode)[key])
    def diff(m,mode):
        r=q(m,mode)
        return num(r["delta_B"])+" ["+num(r["low_B"])+", "+num(r["high_B"])+"]"
    def win(m,mode):
        r=q(m,mode)
        return f"{r['wins']} / {r['ties']} / {r['losses']}"
    text("# 数值附录：纠正了多少，又破坏了多少？\n")
    text("数值来自[独立合成测试](evidence/confirmation.csv)与[程序化压力测试](evidence/procedural.csv)。"
         "RGB 范围为 0 到 255，误差越低越好。表中 **Δ = 校正后 − 同一场景的初始误差**，"
         "负数才是改善。所有输入均为合成视频，不是新的扩散模型输出。\n")
    text("## B · 同样的 32 个场景，改变允许修改的范围\n")
    text("每个场景先汇总全部 17 帧真实目标区的 RGB 绝对误差，再对场景等权平均。"
         "改善、持平、退步按原始整数误差和判定。方括号为场景分层配对自助抽样的 95% 区间，"
         "每个因素组合保留 4 个场景，20,000 次。只反映此设计下的重采样波动，没有做多重比较校正。\n")
    for mode,label in (("exact","精确掩码"),("eroded","掩码向内收缩 2 像素"),("dilated","掩码向外扩展 2 像素")):
        text(f"### {label} · 初始 MAE {rate('guard',mode,'B')}\n")
        rows=[]
        for m in methods:
            r=q(m,mode)
            rows.append([DISPLAY[m],num(r["candidate"]),diff(m,mode),win(m,mode),
                         r["identity"],r["severe"],r["abs_gt_1"],num(r["worst_delta_B"])])
        table(["方法","MAE","Δ [95% 区间]","优 / 平 / 差","未改动","升幅 >5%","Δ >1","最大 Δ"],rows)
    text("**未改动**指整段输出与初始 RGB 完全相同；不代表目标一定恢复。"
         "部分接口只返回实际变更标记，故不能从零标记断言算法主观拒绝了修改。"
         "CSV 中 declared_abstain 指非空掩码而标记数为零，empty_masks 单列，"
         "identity 只看最终像素。相对退步按 20 × 新误差 > 21 × 原误差计算。"
         "初始误差为零时任何正误差都会触发，不能解读为显著视觉损伤。\n")
    text("### 从完美起点到误差、漏标和误改\n")
    rows=[]
    for m in methods:
        r=q(m)
        z=f"{r['zero_B_worse']}/{r['zero_B']}"
        rows.append([DISPLAY[m],z,num(r["zero_B_max_delta"],5),rate(m,"eroded","editable"),
                     rate(m,"dilated","extra_B"),rate(m,"dilated","extra"),
                     num(100*float(q(m,"dilated")["extra_changed_fraction"]),1)+"%"])
    table(["方法","精确时从零变差","零起点最大 Δ","收缩后可改区 MAE","多标区初始","多标区校正后","多标区改动占比"],rows)
    text("可改区只包含真实目标与收缩掩码的交集。漏标的目标像素不能改，按全体真实目标归一后，"
         f"它们固定贡献 {rate('guard','eroded','omit_contrib')} MAE。多标区是扩张后额外允许修改的非目标像素，"
         "改动占比比较新旧 RGB，误差则比较干净参考；两者不可互换。\n")
    text("### 分开看初始填充、局部运动和照明\n")
    strata = ("strong=0","strong=1","moving_panel=0","moving_panel=1","variable_light=0","variable_light=1")
    rows = [["初始填充"]+[num(q("guard","exact",k)["B"]) for k in strata]]
    for m in methods:
        rows.append([DISPLAY[m]]+[num(q(m,"exact",k)["candidate"]) for k in strata])
    table(["精确掩码 MAE","空间填充","相机填充","固定层","运动层","稳光","变光与影"],rows)
    text("每列 16 个场景。相机填充只知道相机平移，并不预知局部纹理运动或光照。"
         "不同列可能来自不同场景，不能直接作因果比较。\n")
    text("### 未报告支持的场景数 · 精确掩码\n")
    table(["方法"]+[str(i) for i in range(8)],
          [[DISPLAY[m]]+[q(m,"exact","cell="+str(i))["declared_abstain"] for i in range(8)] for m in methods])
    text("每格分母为 4。列编号 = 独立运动 × 1 + 光照及阴影 × 2 + 相机填充 × 4。"
         "例如编号 5 代表独立运动、稳定光照、相机填充。其余掩码和各组合的绝对值、"
         "时序误差、有效区域及退步帧计数见 CSV。\n")
    text("## C · 四组独立程序纹理，逐项增加难度\n")
    text("同一个程序世界重复四次：亚像素平移，再加入局部连续形变，再加入外溢阴影，"
         "最后加入镜头硬切。每列只有 4 个配对世界。本表不使用来自 B 的照片、掩码或场景。\n")
    for fill,title in (("spatial","空间填充"),("camera","已知相机平移填充")):
        text(f"### {title} · 校正前后 MAE\n")
        def row(m,k):
            return [num(stress[m,"recovery",cond+"_"+fill][k]) for cond in CONDITIONS]
        rows = [["初始填充"]+row("guard","initial")]
        rows += [[DISPLAY[m]]+row(m,"mae") for m in methods]
        table(["方法","亚像素平移","+ 形变","+ 阴影","+ 硬切"],rows)
    text("### 负对照 · 完美输入的损失与跨切镜依赖\n")
    text("前四列故意将目标区域的干净参考作为输入，理想误差为零。它们只度量破坏，"
         "不纳入恢复效果。后两列单独采用相机填充，仅替换切镜前的纹理，保证切镜后的"
         "观测、初始填充、掩码和参考完全相同。切镜后输出变化说明依赖前一镜头，"
         "**不一定表示误差变大**。\n")
    rows=[]
    for m in methods:
        r=stress[m,"cross_cut_dependence","cut_swap"]
        rows.append([DISPLAY[m]]+[num(stress[m,"perfect_input_damage",k]["mae"],4) for k in CONDITIONS]+
                    [r["influenced"]+"/4",num(r["post_mae"],4)])
    table(["方法","平移损失","形变损失","阴影损失","硬切损失","受影响世界","切镜后两输出间 MAE"],rows)
    ext=stress["guard","recovery","shadow_spatial"]["exterior_error"]
    text("精确掩码外所有方法均保留输入像素。这不等于消除阴影：加入阴影的无切镜条件下，"
         f"目标区外对干净参考的 MAE 仍为 {num(ext)}。\n")
    return "\n".join(lines)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a=p.parse_args()
    text=build(HERE/"evidence")
    if a.check:
        if text!=(HERE/"DETAILS.md").read_text(encoding="utf8"):
            raise ValueError("Appendix differs")
        print("Verified detailed results")
    else:
        print(text,end="")
