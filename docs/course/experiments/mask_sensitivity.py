"""Re-score unaltered candidate outputs on prespecified mask subsets.

Post hoc sensitivity only. No candidate code or model is invoked.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter

from archived_clips import TEST, decode
from check_visible_background import _preview, _red


def masks(src, base):
    m=_red(src)
    core=minimum_filter(m,size=(1,5,5),mode="constant",cval=0)
    tint=(src[...,0]>=108)&(src[...,1]<=150)&(src[...,2]<=150)
    transient=m.mean(axis=0)<=.75
    active=np.abs(src.astype(np.int16)-base).sum(axis=3)>3*16
    core &= tint & transient[None] & active
    return {"all":m,"transient_core":core,"uncertain":m&~core}


def score(pred,ref,m):
    n=int(m.sum())
    residual=pred.astype(np.int16)-ref
    err=int(np.abs(residual[m]).sum())
    edges=0
    grad_pred,grad_ref,grad_residual=0,0,0
    for a,b in ((np.s_[:,:-1,:],np.s_[:,1:,:]),(np.s_[:,:,:-1],np.s_[:,:,1:])):
        inside=m[a]&m[b]
        edges+=int(inside.sum())
        dx=pred[a][inside].astype(np.int16)-pred[b][inside]
        dy=ref[a][inside].astype(np.int16)-ref[b][inside]
        grad_pred+=int(np.abs(dx).sum())
        grad_ref+=int(np.abs(dy).sum())
        grad_residual+=int(np.abs(dx-dy).sum())
    return dict(pixels=n,edges=edges,sum_l1=err,sum_edge_l1=grad_residual,
                gradient_pred=grad_pred,gradient_reference=grad_ref,
                mae=err/(3*n) if n else None,edge_mae=grad_residual/(3*edges) if edges else None,
                gradient_ratio=grad_pred/grad_ref if grad_ref else None)


def summarize(rows):
    result={}
    for region in rows[0]["B"]:
        fields={}
        for metric in ("mae","edge_mae","gradient_ratio"):
            subset=[r for r in rows if r["B"][region][metric] is not None]
            fields[metric+"_support"]=len(subset)
            for tag in ("B","X"):
                fields[tag+"_"+metric]=mean(r[tag][region][metric] for r in subset) if subset else None
        fields["pixels"]=sum(r["B"][region]["pixels"] for r in rows)
        fields["delta_pct"]=100*(1-fields["X_mae"]/fields["B_mae"]) if fields["B_mae"] else None
        result[region]=fields
    return result


def validate_prediction(folder,cid,data):
    tag=f"M_{cid:04d}"
    rec=json.loads((folder/"result.json").read_bytes())
    record=next(r for r in rec["records"] if r["clip"]==tag)
    if data["yuv_sha256"]!=record["yuv_sha256"]:
        raise ValueError("Wrong source hash")
    with np.load(folder/f"{tag}.npz",allow_pickle=False) as z:
        if not np.array_equal(z["frames"],data["frames"]):
            raise ValueError("Wrong frame IDs")
        pred=z["pred"]
    if pred.dtype!=np.uint8 or pred.shape!=data["baseline"].shape:
        raise ValueError("Wrong prediction shape")
    if sha256(pred.tobytes()).hexdigest()!=record["prediction_sha256"]:
        raise ValueError("Modified prediction")
    return pred,record["X"]["mae"],rec["sha256"]


def main(examples,folders):
    with Image.open(examples/"M_0005_filmstrip.png") as sheet:
        src=_preview(np.asarray(sheet.convert("RGB")))[0]
        counts=[int(n) for n in _red(src).sum(axis=(1,2))]
    out=dict(scope="Post hoc sensitivity on the same outputs; no mask, gate or eligibility changes.",
             M_0005_preview_red_pixels=dict(zip(("0","20","40","60","80"),counts)),runs={})
    for cid in TEST:
        data=decode(examples,cid)
        base=data["baseline"]
        ref=data["reference"]
        regions=masks(data["overlay"],base)
        before={name:score(base,ref,mask) for name,mask in regions.items()}
        for folder in folders:
            pred,mae,h=validate_prediction(folder,cid,data)
            after={name:score(pred,ref,mask) for name,mask in regions.items()}
            if after["all"]["mae"]!=mae:
                raise ValueError("Canonical score mismatch")
            for tag in (before,after):
                for key in ("pixels","sum_l1"):
                    if tag["all"][key]!=tag["transient_core"][key]+tag["uncertain"][key]:
                        raise ValueError("Strata do not partition the original scores")
            out["runs"].setdefault(h,{"rows":[]})["rows"].append(dict(clip=f"M_{cid:04d}",B=before,X=after))
            del pred
        del data,base,ref,regions
    for result in out["runs"].values():
        result["means"]=summarize(result["rows"])
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--examples",type=Path,default=Path("examples/prove_m"))
    cli.add_argument("runs",nargs="+",type=Path)
    args=cli.parse_args()
    print(json.dumps(main(args.examples,args.runs),indent=2,allow_nan=False))
