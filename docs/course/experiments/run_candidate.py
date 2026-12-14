"""Score a pinned candidate, with references used only for post-hoc diagnostics."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from scipy.ndimage import minimum_filter

from archived_clips import decode, DEV, TEST
from check_visible_background import _red
from paired_study import measure

def digest(p):
    return sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def load_fn(path, fn, pinned):
    if digest(path) != pinned:
        raise ValueError("Candidate does not match the declared implementation")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    sys.path.insert(1, str(path.parent))
    try:
        import cv2
    except ImportError:
        pass
    else:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
    spec.loader.exec_module(module)
    return getattr(module, fn)

def diagnostics(prediction, reference, mask, overlay, old):
    # Estimate directions only on interiors, where the published tint formula
    # is meaningful. This is not a semantic ghost detector.
    inner = minimum_filter(mask, size=(1, 5, 5), mode="constant", cval=0)
    residual, reference_roi = prediction[inner], reference[inner].astype(np.float32)
    original = np.clip((overlay[inner].astype(np.float32)-[115.,0.,0.])/.55, 0, 255)
    direction = original-reference_roi
    projection = np.sum((residual-reference_roi)*direction, axis=-1)
    norm = np.sum(direction**2, axis=-1)
    support = norm >= 45**2
    ghost = np.clip(projection[support]/norm[support], 0, 1)
    count = 3*(mask.size-int(mask.sum()))
    outside = np.abs(prediction.astype(np.int16)-reference)
    outside[mask] = 0
    return dict(fg_projection=float(ghost.mean()) if len(ghost) else None,
                fg_support=len(ghost),
                outside_mae=float(outside.sum()/count) if count else None,
                outside_changed_pixels=int(((prediction!=old).any(axis=-1)&~mask).sum()))

def check_fn(fn, src, mask, old):
    t=perf_counter()
    result = fn(src.copy(), mask.copy(), old.copy())
    elapsed=perf_counter()-t
    if not (isinstance(result,tuple) and len(result)==2):
        raise TypeError("Expected (RGB, used)")
    pred, used = result
    if pred.shape!=old.shape or pred.dtype!=np.uint8:
        raise TypeError("Invalid prediction type or shape")
    if used.shape!=mask.shape or used.dtype!=bool:
        raise TypeError("Invalid used-mask type or shape")
    return pred,used,elapsed

def run_clip(fn, data, name, out, save):
    src,old,ids = data["overlay"],data["baseline"],data["frames"]
    mask=data["mask"] if "mask" in data else _red(src)
    pred,used,elapsed=check_fn(fn,src,mask,old)
    count=mask.sum(axis=(1,2))
    ref=data["reference"]
    stats = dict(clip=name, frames=len(ids), scored=int(np.count_nonzero(count)),
                 mask_pixels=int(count.sum()), seconds=elapsed,
                 used_outside=int((used & ~mask).sum()),
                 changed_not_used=int(((pred!=old).any(axis=-1)&~used).sum()))
    if "yuv_sha256" in data:
        stats.update(blob=data["blob"],yuv_sha256=data["yuv_sha256"])
    if "source" in data:
        stats.update(source=data["source"])
    trace={}
    for key, arr, taken in (("B",old,np.zeros_like(mask)),("X",pred,used)):
        score,t=measure(arr,ref,mask,taken,old,ids)
        score.update(diagnostics(arr,ref,mask,src,old))
        trace[key]=t
        delta=t["l1"]-trace["B"]["l1"]
        score.update(better=int((delta<0).sum()),tied=int(((delta==0)&(count>0)).sum()),
                     worse=int((delta>0).sum()),worse_over_one=int((delta>3*count).sum()))
        stats[key]=score
    scores = []
    for i,f in enumerate(ids):
        row=dict(clip=name,frame=int(f),mask_pixels=int(count[i]),adjacent_overlap=int(trace["B"]["overlap"][i]))
        for key in trace:
            for field in ("l1","reused","temporal_l1"):
                row[key+"_"+field]=int(trace[key][field][i])
        scores.append(row)
    if save:
        np.savez(out/(name+".npz"),frames=ids,pred=pred,used=used)
    stats["prediction_sha256"]=sha256(pred.tobytes()).hexdigest()
    return stats,scores

def summarize(records, rows):
    means={}
    for key in ("B","X"):
        means[key]={}
        for field in ("mae","temporal","coverage","fg_projection","outside_mae"):
            values=[r[key][field] for r in records if r[key][field] is not None]
            means[key][field]=float(np.mean(values)) if values else None
        for field in ("better","tied","worse","worse_over_one","outside_channels","outside_changed_pixels","fg_support"):
            means[key][field]=sum(r[key][field] for r in records)
    def gain(records):
        n=sum(r["B"]["mae"] for r in records)
        return 100*(1-sum(r["X"]["mae"] for r in records)/n) if n else None
    extrema=[dict(clip=r["clip"], frame=r["frame"], mask_pixels=r["mask_pixels"],
                  delta=(r["X_l1"]-r["B_l1"])/(3*r["mask_pixels"]),
                  B=r["B_l1"]/(3*r["mask_pixels"]),X=r["X_l1"]/(3*r["mask_pixels"]))
             for r in rows if r["mask_pixels"]]
    return dict(means=means, gain_pct=gain(records),
        clip_gain_pct={r["clip"]:gain([r]) for r in records},
        at_least_1pct=sum(r["X"]["mae"]<=.99*r["B"]["mae"] for r in records),
        leave_one_out_pct={r["clip"]:gain([v for v in records if v is not r]) for r in records},
        severe=[r["clip"] for r in records if r["X"]["mae"]>1.05*r["B"]["mae"] or r["X"]["worse_over_one"]>.1*r["scored"]],
        ghost_defined_clips=sum(r["B"]["fg_projection"] is not None for r in records),
        worst=max(extrema,key=lambda x:x["delta"]),best=min(extrema,key=lambda x:x["delta"]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--examples",type=Path,default=Path("examples/prove_m"))
    p.add_argument("--corne",type=Path,default=Path("assets/corne"))
    p.add_argument("--module",type=Path,required=True)
    p.add_argument("--fn",required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--split",choices=("dev","archive","validation","confirmation","permanent"),required=True)
    p.add_argument("--save",action="store_true",help="retain uncompressed output arrays")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    fn=load_fn(a.module.resolve(),a.fn,a.sha256)
    if a.split in ("dev","archive"):
        inputs=((f"M_{cid:04d}",decode(a.examples,cid)) for cid in (DEV if a.split=="dev" else TEST))
    else:
        from control_sequences import generate
        inputs=generate(a.corne,a.split)
    records,rows=[],[]
    for name,data in inputs:
        entry,detail=run_clip(fn,data,name,a.out,a.save)
        print(name,entry["B"]["mae"],entry["X"]["mae"],entry["X"]["temporal"],entry["X"]["worse_over_one"],flush=True)
        records.append(entry)
        rows.extend(detail)
        del data
    if digest(a.module)!=a.sha256:
        raise ValueError("Module changed during evaluation")
    with (a.out/"per_frame.csv").open("w",encoding="utf8",newline="") as file:
        writer=csv.DictWriter(file,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result=dict(split=a.split, candidate=a.module.name+":"+a.fn, sha256=a.sha256,
                evaluation=summarize(records,rows), records=records,
                evaluator_sha256=digest(Path(__file__)))
    (a.out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["evaluation"],indent=2,allow_nan=False))

if __name__=="__main__":
    main()
