"""Run labeled, exploratory failure cases generated from two procedural seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from challenge import KIT, check_manifest, load_method

KINDS = ("natural_red","moving_light","unmarked","clean_ghost","combined","blur","perfect","permanent")
SEEDS = (1047,1145)


def run(labels):
    from run_candidate import run_clip
    import numpy as np
    sys.path.insert(1,str(KIT))
    from pressure import build
    manifest = check_manifest()
    methods = {name:load_method(manifest["methods"][name]) for name in labels}
    rows=[]
    for kind in KINDS:
        for seed in SEEDS:
            src,mask,baseline,actual,ref = build(kind,seed)
            data=dict(overlay=src,mask=mask,baseline=baseline,reference=ref,frames=np.arange(len(mask)))
            record={"kind":kind,"seed":seed}
            for label,method in methods.items():
                info,frames=run_clip(method,data,kind,None,False)
                delta=[(r["X_l1"]-r["B_l1"])/(3*r["mask_pixels"]) for r in frames if r["mask_pixels"]]
                record["B"]=info["B"]["mae"]
                record[label]=dict(mae=info["X"]["mae"],temporal=info["X"]["temporal"],
                                   max_increase=max(delta),worse_over_one=info["X"]["worse_over_one"],
                                   outside_channels=info["X"]["outside_channels"])
            rows.append(record)
            print(kind,seed,"B",round(record["B"],3),
                  " ".join(f"{name}:{record[name]['mae']:.3f}" for name in methods),flush=True)
    return dict(scope="Exploratory stress on procedural scenes. Includes designed failures; not confirmation.",
                method_sha256={name:manifest["methods"][name]["sha256"] for name in methods},
                frames_per_seed=13, rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods",nargs="+",choices=check_manifest()["methods"])
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Please use a fresh destination.")
    data=run(args.methods)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
