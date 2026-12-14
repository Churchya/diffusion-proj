"""Red-preview mask vs exact binary masks on the 8 open controls only.

Keep RGB and fallback fixed. Isolate mask supplied to inference and the mask
used at scoring. This does not emulate the archives' loss or panel resize.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from check_visible_background import _red
from control_sequences import generate
from paired_study import measure
from run_candidate import load_fn


PIN = "8966951a674156996deb2838eeaa4061680f53ce7c11e3c2c670c4af0f40eb3d"


def scores(im, truth, base, mask, frames):
    used = (im != base).any(axis=3)
    v, tr = measure(im, truth, mask, used & mask, base, frames)
    residual = im.astype(np.int16)-truth
    n = int(mask.sum())
    overlap = mask[1:] & mask[:-1]
    if n:
        assert np.abs(residual[mask]).mean() == v["mae"]
    if overlap.any():
        assert np.abs(np.diff(residual, axis=0)[overlap]).mean() == v["temporal"]
    diff = tr["l1"]-np.where(mask[...,None],
        np.abs(base.astype(np.int16)-truth),0).sum(axis=(1,2,3))
    v.update(mask_px=n, scored=int(mask.any(axis=(1,2)).sum()),
             worse=int((diff>0).sum()), worse_over_one=int((diff>3*mask.sum(axis=(1,2))).sum()))
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corne",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    manifest=json.loads(a.manifest.read_bytes())
    assert manifest["split"]=="validation" and manifest["sha256"]==PIN
    known={r["clip"]:r["prediction_sha256"] for r in manifest["records"]}
    recover=load_fn(Path(__file__).with_name("guarded_residual.py"),"recover",PIN)
    rows=[]
    for clip,d in generate(a.corne,"validation"):
        src,b,exact=d["overlay"],d["baseline"],d["mask"]
        proxy=_red(src)
        data=dict(B=b)
        cuts={"exact":exact,"red":proxy}
        row=dict(clip=clip, true_positive=int((exact & proxy).sum()),
                 false_positive=int((~exact & proxy).sum()),
                 false_negative=int((exact & ~proxy).sum()))
        for name,m in cuts.items():
            src.setflags(write=False); b.setflags(write=False); m.setflags(write=False)
            pred,used=recover(src,m,b)
            assert not used[~m].any()
            np.testing.assert_array_equal((pred!=b).any(axis=3),used)
            key=sha256(pred.tobytes()).hexdigest()
            if name=="exact" and key!=known[clip]:
                raise ValueError("Mismatch with frozen G validation")
            data[name]=pred
            row[name+"_sha256"]=key
        for name,im in data.items():
            for label,region in cuts.items():
                row[name+"_score_"+label]=scores(im,d["reference"],b,region,d["frames"])
        rows.append(row)
        print(clip,row["true_positive"],row["false_positive"],row["false_negative"],
              row["red_score_exact"]["mae"],row["red_score_red"]["mae"],flush=True)
    assert len(rows)==8
    summary={k:sum(row[k] for row in rows)
             for k in ("true_positive","false_positive","false_negative")}
    t=summary["true_positive"]
    summary.update(precision=t/(t+summary["false_positive"]),
                   recall=t/(t+summary["false_negative"]),
                   iou=t/(t+summary["false_negative"]+summary["false_positive"]))
    for k in rows[0]:
        if "_score_" not in k:
            continue
        stats={}
        for field in ("mae","temporal","coverage"):
            valid=[row[k][field] for row in rows if row[k][field] is not None]
            stats[field]=float(np.mean(valid)) if valid else None
            stats[field+"_defined"]=len(valid)
        for field in ("outside_channels","worse","worse_over_one","scored","mask_px"):
            stats[field]=sum(row[k][field] for row in rows)
        summary[k]=stats
    out=dict(split="validation",sha256=PIN,records=rows,summary=summary)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(summary)


if __name__=="__main__":
    main()
