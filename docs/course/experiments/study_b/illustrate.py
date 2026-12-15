"""Offline illustration of the frozen scores. No network; never changes evidence.

python .../study_b/illustrate.py --mode chart --out new_path
python .../study_b/illustrate.py --mode procedural --out other_path
For third-party content only, see ILLUSTRATION.md before using --mode local.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

import study
import evaluate_b as ev
import numpy as np
import paired_b as paired
import stress_fixture as sim
import robust_controls as rc

HERE = Path(__file__).resolve().parent
PAPER, INK, DIM = "#F8F7F3", "#112844", "#4F6378"
LINE, SIGNAL, WARN, PALE = "#D5D9DE", "#126871", "#A83E33", "#E6F0ED"
F8 = 8  # 0-based middle frame in B
F9 = 9  # 0-based middle frame in C


class Canvas:
    def __init__(self, size):
        self.im = Image.new("RGB",size,PAPER)
        self.d = ImageDraw.Draw(self.im)
        font_dir = Path.home()/".local"/"share"/"fonts"
        win = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
        self.fonts = next(((a,b) for a,b in (
            (font_dir/"NotoSansCJKsc-Regular.otf",font_dir/"NotoSansCJKsc-Bold.otf"),
            (win/"msyh.ttc",win/"msyhbd.ttc"),
            (Path("/System/Library/Fonts/PingFang.ttc"),)*2)
            if a.exists() and b.exists()),None)

    def lang(self, zh, en):
        return zh if self.fonts else en

    def text(self,x,y,label,size,width,color=INK,bold=False,right=False):
        while size >= 13:
            f = (ImageFont.truetype(str(self.fonts[int(bold)]),size)
                 if self.fonts else ImageFont.load_default(size=size))
            box = self.d.textbbox((0,0),label,font=f)
            if box[2]-box[0] <= width:
                self.d.text((x-box[0]-(box[2]-box[0] if right else 0),
                             y-round((box[3]+box[1])/2)),label,fill=color,font=f)
                return
            size -= 1
        raise ValueError("Label too wide: "+label)

    def rule(self, y):
        self.d.line((52,y,self.im.width-52,y),LINE,2)


def selected(rows):
    """The deterministic selection in ILLUSTRATION.md; no per-frame search."""
    exact = [r for r in rows if r["mode"]=="exact"]
    gain = lambda r: r["baseline"]["mae"]-r["prediction"]["mae"]
    eligible = sorted((r for r in exact if r["cell"]&1 and gain(r)>0),
                      key=lambda r:(gain(r),r["scene"]))
    ok = eligible[(len(eligible)-1)//2] if eligible else None
    worst = min(exact,key=lambda r:(gain(r),r["scene"]))
    if gain(worst) >= -1:
        erosion = sorted((r for r in rows if r["mode"]=="eroded"),
                         key=lambda r:(r["prediction"]["mae"],r["scene"]))
        worst = erosion[(len(erosion)-1)//2]
    return [r for r in (ok,worst) if r is not None]


def replay(job,d,row,procedural=False):
    fn = ev.load_fn(HERE/job["module"],job["fn"],job["sha256"])
    info = {}
    pred,changed = fn(d["raw"].copy(),d["mask"].copy(),d["baseline"].copy(),diagnostics=info)
    h1,h2 = ("prediction","support") if procedural else ("prediction_sha256","support_sha256")
    ev.check(rc.checksum(pred)==row[h1] and rc.checksum(changed)==row[h2],
             "Replay did not match the sealed predictions; check numerical environment")
    ev.check(np.array_equal(changed,np.any(pred!=d["baseline"],axis=3)), "Changed flags")
    ev.check(not (changed & ~d["mask"]).any(), "Outside changes")
    return pred,changed,info,sys.modules[fn.__module__]


def count_sources(d,changed,info,mod,t):
    """Post-hoc only. Rebuild accepted donor counts from the frozen estimated tracks.

    Passing a visibility check at a coordinate never proves surface identity.
    No scoring reference is used to select a point or change a prediction.
    """
    mask = d["mask"]
    rgb = np.where(mask[...,None],np.uint8(0),d["raw"])
    tracks = [mod._Track(np.asarray(offset),mask.shape) for offset in info.get("paths",[])]
    if not tracks:
        ev.check(not changed.any(),"Missing registration")
        return {"changed":0,"registered":False}
    visible = ~mod.maximum_filter(mask,(1,7,7))
    steady = mod._steady(tracks[0],rgb,visible)
    if len(tracks)>1:
        moving = mod._belongs(*tracks,rgb,visible,steady)
        own = [~moving,moving]
    else:
        own = [np.ones_like(mask)]
    clean = ~mod._extended(mask,rgb,tracks,mod._actor(mask,tracks[0]))
    ev.check(not np.any(clean & mask), "Candidate sampled a marked point")
    n = np.zeros_like(mask,dtype=np.int16)
    clear = n.copy()
    for path,belongs in zip(tracks,own):
        for src,out in ((clean,n),(clean & ~d["truth"],clear)):
            counts = path.pull(path.align(src & belongs).sum(axis=0))
            out[belongs] = counts[belongs]
    ev.check(not np.any(changed & (n<1)), "Changed without direct support")
    def counts(m):
        return dict(changed=int(m.sum()),single=int((m & (n==1)).sum()),
                    multiple=int((m & (n>=2)).sum()),
                    no_true_clear=int((m & (clear==0)).sum()),
                    any_mark_missed=int((m & (clear<n)).sum()))
    keep = np.zeros_like(changed)
    keep[t] = changed[t]
    stats = dict(registered=True,clip=counts(changed),frame=counts(keep),
                 tracks=len(tracks),steady=bool(steady),certificates=info["cert"])
    if changed[t].any():
        # Fixed choice: deepest changed point, then row-major tie-break.
        from scipy.ndimage import distance_transform_edt
        radius = distance_transform_edt(mask[t])*changed[t]
        y,x = np.unravel_index(radius.argmax(),radius.shape)
        i = next(k for k,a in enumerate(own) if a[t,y,x])
        track = tracks[i]
        target = np.array([y,x])
        others = []
        for k,q in enumerate(track.offset):
            a,b = target+q-track.offset[t]
            if (0<=a<mask.shape[1] and 0<=b<mask.shape[2] and
                    clean[k,a,b] and own[i][k,a,b]):
                others.append([k,int(a),int(b),bool(not d["truth"][k,a,b])])
        ev.check(len(others)==int(n[t,y,x]) and all(q[0]!=t for q in others),"Donor audit")
        stats["sample"] = dict(target_tyx=[t,int(y),int(x)],donor_tyx_true_clear=others)
    return stats


def panel_data(d,p,t):
    return d["raw"][t],d["baseline"][t],p[t],d["reference"][t]


def local(args,job):
    ev.check(args.corne and args.corne.is_dir(), "Provide authorized CORNE directory")
    base = args.evidence/"confirmation"
    data,_ = paired.read_runs(base,["guard","lwt"],"confirmation")
    path = base/"inputs.json"
    if not path.exists():
        path = base/"lwt"/"inputs.json"
    meta = json.loads(path.read_bytes())
    cases = {r["scene"]:r for r in ev.verify_fixture() if r["split"]=="confirmation"}
    panels,stats = [],[]
    for r in selected(data["lwt"]):
        cid,mode = r["scene"],r["mode"]
        case = cases[cid]
        d = next(d for m,d in rc.build(args.corne,case) if m==mode)
        ev.check(d["meta"]==meta[cid+"_"+mode],"Input drift")
        p,z,info,mod = replay(job,d,r)
        details = count_sources(d,z,info,mod,F8)
        stats.append(dict(scene=cid,mode=mode,cell=case["cell"],frame=F8,frames=rc.T,
                     baseline=r["baseline"]["mae"],prediction=r["prediction"]["mae"],
                     omitted=r["prediction"]["omitted_contribution"],
                     edited=r["prediction"]["editable_contribution"],
                     fingerprint=r["prediction_sha256"],diagnostics=details))
        panels.append(panel_data(d,p,F8))
    ev.write(args.out/"local.json",stats)
    render(args.out/"local.png",panels,stats,False)


def procedural(args,job):
    src = args.evidence/"procedural"/"lwt"/"result.json"
    report = json.loads(src.read_bytes())
    known = json.loads((HERE/"procedural_inputs.json").read_bytes())
    panels,stats = [],[]
    for i,item in enumerate(sim.generate()):
        seed,condition,fill,raw,mask,b,ref,_ = item
        if seed != sim.SEEDS[0]:
            break
        if condition not in ("pan","shadow") or fill!="spatial":
            continue
        ev.check(known[i]==sim.metadata(item),"Fixture drift")
        r = report["records"][i]
        ev.check((seed,condition,fill)==(r["seed"],r["condition"],r["fill"]),"Record mismatch")
        d = dict(raw=raw,mask=mask,truth=mask,baseline=b,reference=ref)
        p,z,info,mod = replay(job,d,r,True)
        details = count_sources(d,z,info,mod,F9)
        stats.append(dict(scene=str(seed),mode=condition,frame=F9,frames=sim.N,
                     baseline=ev.ratio(r["initial_error"],r["target"]),
                     prediction=ev.ratio(r["abs_error"],r["target"]),fingerprint=r["prediction"],
                     diagnostics=details))
        panels.append(panel_data(d,p,F9))
    ev.write(args.out/"procedural.json",stats)
    render(args.out/"procedural.png",panels,stats,True)


def render(path,panels,stats,procedural):
    ev.check(bool(panels), "No eligible scene")
    c = Canvas((2080,270+438*len(panels)))
    l = c.lang
    title = (l("镜头不再整像素平移时","Beyond whole-pixel camera motion")
             if procedural else l("遮挡背后，哪些纹理能被找回？","Which covered details can be seen elsewhere?"))
    c.text(52,54,title,52,1570,INK,True)
    c.text(2028,54,"C  /  PROCEDURAL" if procedural else "B  /  LOCAL  ONLY",25,370,SIGNAL,True,True)
    c.text(52,112,l("每行四幅对应同一帧。数字是整段视频在真实目标区内的 RGB 平均绝对误差，越低越好。",
        "Each row shows a single frame. Scores are full-clip RGB MAE over the true object region. Lower is better."),26,1950,DIM)
    names = [l("带遮挡的输入","Observation"),l("初始填充","Initial fill"),
             l("跨帧校正  /  LWT","Corrected  /  LWT"),l("干净参考","Clean reference")]
    for j,n in enumerate(names):
        c.text(52+499*j,177,n,31,475,SIGNAL if j==2 else INK,True)
    for i,(panel,s) in enumerate(zip(panels,stats)):
        y = 216+438*i
        c.rule(y-9)
        for j,array in enumerate(panel):
            frame = Image.fromarray(array)
            scaled = frame.resize((2*frame.width,2*frame.height),Image.Resampling.NEAREST)
            ox = 52+499*j+(479-scaled.width)//2
            c.im.paste(scaled,(ox,y+(320-scaled.height)//2))
        def caption(zh,en):
            return l(zh,en)
        mode = s["mode"]
        if procedural:
            label = caption("亚像素平移","Subpixel pan") if mode=="pan" else caption("平移、形变与阴影","Pan, deformation and shadow")
            sub = caption("程序纹理","Procedural seed")+" "+s["scene"]
        else:
            label = caption("掩码漏标","Eroded mask") if mode=="eroded" else caption("精确掩码","Exact mask")
            sub = s["scene"]+"  /  "+(caption("已知相机位移填充","Camera fill") if s["cell"]&4 else caption("空间填充","Spatial fill"))
        c.text(52,y+356,label,28,476,INK,True)
        c.text(52,y+392,sub,23,475,DIM)
        c.text(551,y+361,f"{s['baseline']:.3f}",37,460,INK,True)
        c.text(1050,y+361,f"{s['prediction']:.3f}",37,460,SIGNAL,True)
        delta = s["prediction"]-s["baseline"]
        c.text(1549,y+354,(caption("误差变化","Change")+f"  {delta:+.3f}"),26,465,
               WARN if delta>0 else SIGNAL,True)
        if mode=="eroded":
            extra = caption("漏标贡献","Omission term")+f"   {s['omitted']:.3f}"
        else:
            n = s["diagnostics"].get("clip",{}).get("changed",0)
            extra = caption("整段改动像素","Changed pixels")+f"   {n:,}"
        c.text(1549,y+392,extra,23,475,DIM)
    footer = (l("原创程序纹理 · 空间近邻填充 · 第 9 帧（从 0 开始）· 非扩散模型推理",
              "Procedural textures  /  Spatial fill  /  Frame 9 (zero-based)  /  Not a diffusion rerun")
              if procedural else l("矩形纹理是第二层背景 · 第 8 帧（从 0 开始）· 照片合成，非扩散模型推理 · 仅供本地核验",
              "Photo composites  /  Frame 8 (zero-based)  /  Not a diffusion rerun  /  Local verification only"))
    c.text(52,c.im.height-24,footer,23,1970,DIM)
    c.im.save(path,optimize=True)


def chart(args):
    table = args.evidence/"confirmation.csv"
    with table.open(encoding="utf8", newline="") as f:
        rows = {(r["method"],r["mode"]):r for r in csv.DictReader(f) if r["group"]=="all"}
    names = {"base":"Initial fill", "v2":"V2","guard":"SATR-G","illum":"SATR-W","w2":"W2",
             "lwt":"LWT", "leb":"LEB", "layersync":"LayerSync","temporal":"Temporal witness"}
    methods = ["base",*study.check_lock()]
    modes = ("exact","eroded","dilated")
    known = {key:float(v["omit_contrib"]) for key,v in rows.items()}
    ev.check(len({v for k,v in known.items() if k[1]=="eroded"})==1,"Unexpected omission changes")
    floor = known["guard","eroded"]
    def value(method,mode):
        row = rows["guard" if method=="base" else method,mode]
        ev.check(int(row["n"])==32,"Need 32 scenes")
        return float(row["B" if method=="base" else "candidate"])
    top = max(value(k,m) for k in methods for m in modes)
    maximum = max(5,int(np.ceil(top/5))*5)
    c = Canvas((1970,1116))
    l = c.lang
    c.text(56,72,l("掩码少标两像素，代价有多大？","What does a two-pixel mask erosion cost?"),51,1430,INK,True)
    c.text(1914,72,"B  /  32 SCENES",27,410,SIGNAL,True,True)
    c.text(56,134,l("同一批 32 个合成场景，三种掩码。全部按真实目标区计算 RGB 平均绝对误差；场景等权，越低越好。",
        "Same 32 synthetic scenes, three masks. RGB MAE over the true object, equal weight per scene. Lower is better."),26,1840,DIM)
    cols = [387,913,1439]
    titles = [l("精确掩码","Exact mask"),l("向内收缩 2 像素","Eroded 2 px"),l("向外扩展 2 像素","Dilated 2 px")]
    c.text(56,219,l("输入与校正方法","Input and method"),26,300,INK,True)
    for j,head in enumerate(titles):
        c.text(cols[j],219,head,28,428,INK,True)
    c.rule(255)
    for i,k in enumerate(methods):
        y = 300+i*78
        if i in (1,5):
            c.rule(y-39)
        color = "#8D9BAA" if k=="base" else SIGNAL if i>=5 else "#354F70"
        nm = l("初始填充","Initial fill") if k=="base" else names[k]
        c.text(56,y,nm,27,314,INK,True)
        for j,m in enumerate(modes):
            x = cols[j]
            v = value(k,m)
            extent = round(338*v/maximum)
            c.d.rectangle((x,y-10,x+338,y+10),fill="#E5E8E9")
            if extent>0:
                c.d.rectangle((x,y-10,x+extent,y+10),fill=color)
            if m=="eroded":
                c.d.rectangle((x,y-10,x+round(338*floor/maximum),y+10),fill="#C96951")
            c.text(x+468,y,f"{v:.3f}",25,119,INK,True,True)
    c.rule(969)
    c.d.rectangle((56,1007,79,1030),fill="#C96951")
    c.text(98,1019,l(f"漏标区域不能被改写，单这一项就贡献了 {floor:.3f} 的误差。",
        f"Missed target pixels cannot be edited. Their fixed contribution alone is {floor:.3f} MAE."),28,1770,WARN,True)
    c.text(56,1075,l(f"统一横轴 0 至 {maximum}。初始填充按场景固定为空间近邻或已知相机平移填充；不是扩散模型推理结果。",
        f"Scale: 0 to {maximum}. Each scene starts with a spatial or camera-aware synthetic fill, not a diffusion output."),23,1840,DIM)
    c.im.save(args.out/"error-budget.png",optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("chart","procedural","local"),default="chart")
    p.add_argument("--out",type=Path,required=True,help="New directory only")
    p.add_argument("--evidence",type=Path,default=HERE/"evidence")
    p.add_argument("--corne",type=Path,help="Local-only authorized CORNE directory")
    a = p.parse_args()
    job = study.check_lock()["lwt"]
    a.out.mkdir(parents=True,exist_ok=False)
    if a.mode=="local":
        local(a,job)
    elif a.mode=="procedural":
        procedural(a,job)
    else:
        chart(a)
    print("Saved",a.mode,"figure in",a.out)


if __name__=="__main__":
    main()
