"""Audit saved runs. Diagnostics are distinct from model inference and blind scores."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean

from archived_clips import TEST

def load_run(folder):
    doc=json.loads((folder/"result.json").read_bytes())
    with (folder/"per_frame.csv").open(encoding="utf8",newline="") as inp:
        rows=list(csv.DictReader(inp))
    seen=list(dict.fromkeys(r["clip"] for r in rows))
    if seen != [r["clip"] for r in doc["records"]]:
        raise ValueError("Mismatched per-clip and per-frame IDs")
    if doc["split"]=="archive" and seen!=[f"M_{i:04d}" for i in TEST]:
        raise ValueError("Incomplete archive")
    if len(seen)!={"archive":9, "dev":2,"validation":8,"confirmation":24,"permanent":2}[doc["split"]]:
        raise ValueError("Wrong split length")
    records=doc["records"]
    for r in records:
        sample=[d for d in rows if d["clip"]==r["clip"]]
        expected=list(range(81 if doc["split"] in ("archive","dev") else 13))
        if doc["split"]=="archive":
            expected=[t for t in expected if t%20]
        if [int(d["frame"]) for d in sample]!=expected:
            raise ValueError("Wrong frame IDs")
        pixels=sum(int(d["mask_pixels"]) for d in sample)
        overlap=sum(int(d["adjacent_overlap"]) for d in sample)
        if not (pixels and overlap):
            raise ValueError("Empty clip support")
        if pixels!=r["mask_pixels"] or r["scored"]!=sum(int(d["mask_pixels"])>0 for d in sample):
            raise ValueError("Support mismatch")
        for label in ("B","X"):
            mae=sum(int(d[label+"_l1"]) for d in sample)/(3*pixels)
            temporal=sum(int(d[label+"_temporal_l1"]) for d in sample)/(3*overlap)
            if mae!=r[label]["mae"] or temporal!=r[label]["temporal"]:
                raise ValueError("MAE or temporal mismatch")
        bad=sum(int(d["X_l1"])-int(d["B_l1"])>3*int(d["mask_pixels"]) for d in sample)
        if bad!=r["X"]["worse_over_one"]:
            raise ValueError("Wrong tail count")
    for tag in ("B","X"):
        for field in ("mae","temporal","fg_projection","outside_mae"):
            values=[r[tag][field] for r in records if r[tag][field] is not None]
            result=doc["evaluation"]["means"][tag][field]
            if not (math.isclose(mean(values),result) if values else result is None):
                raise ValueError("Wrong equal-clip summary")
    return doc

def assert_paired(current,prior):
    if current["split"]!=prior["split"] or current["evaluator_sha256"]!=prior["evaluator_sha256"]:
        raise ValueError("Incompatible split or evaluator")
    for a,b in zip(current["records"],prior["records"]):
        for k in ("clip","blob","yuv_sha256","source","mask_pixels","B"):
            if a.get(k)!=b.get(k):
                raise ValueError(f"Not a paired comparison: {k}")

def get_row(doc):
    e=doc["evaluation"]
    row=dict(method=doc["candidate"],sha256=doc["sha256"],gain_vs_B_pct=e["gain_pct"],
             improved_by_1pct=e["at_least_1pct"],worst_frame=e["worst"],best_frame=e["best"],
             violations=e["severe"],**e["means"]["X"])
    row["min_leave_one_out_gain_pct"]=min(e["leave_one_out_pct"].values())
    row["gain_by_clip_pct"]=e["clip_gain_pct"]
    row["support_clips"]=e["ghost_defined_clips"]
    return row

def check_archive(run, v2, stage2):
    assert_paired(run,v2)
    # Cross-check B and V2 full-precision results against prior paired code.
    if len(stage2["records"])!=len(v2["records"]):
        raise ValueError("Incorrect comparator")
    for prev,oracle in zip(v2["records"],stage2["records"]):
        if oracle["clip"]!=prev["clip"] or prev["yuv_sha256"]!=oracle["yuv_sha256"]:
            raise ValueError("Source hash mismatch")
        for k in ["mae","temporal","worse_over_one"]:
            if prev["B"][k]!=oracle["B"][k] or prev["X"][k]!=oracle["V2"][k]:
                raise ValueError(f"Independent aggregate disagrees: {k}")
    X=get_row(run)
    B=run["evaluation"]["means"]["B"]
    I=stage2["evaluation"]["means"]["V1"]
    II=get_row(v2)
    X["gain_vs_V2_pct"]=100*(1-X["mae"]/II["mae"])
    checks=dict(
        mean_gain_vs_B_5pct=X["mae"]<=.95*B["mae"],
        better_than_V1=X["mae"]<I["mae"],
        five_clips_at_least_1pct=X["improved_by_1pct"]>=5,
        mean_temporal_not_worse_than_B_or_V1=X["temporal"]<=min(B["temporal"],I["temporal"]),
        no_clip_regresses_over_5pct=all(r["X"]["mae"]<=1.05*r["B"]["mae"] for r in run["records"]),
        per_clip_over_one_at_most_10pct=all(r["X"]["worse_over_one"]<=.1*r["scored"] for r in run["records"]),
        unchanged_outside=X["outside_channels"]==0,
        mean_gain_vs_V2_2pct=X["mae"]<=.98*II["mae"],
        mean_temporal_not_worse_than_V2=X["temporal"]<=II["temporal"],
        projection_not_worse_than_V2=(X["support_clips"]==9 and X["fg_projection"]<=II["fg_projection"]))
    X.update(checks=checks,passed_archive=all(checks.values()))
    return X

def archive(folders, comparator, benchmark):
    stage2=json.loads(benchmark.read_bytes())
    v2=load_run(comparator)
    rows=[check_archive(load_run(p),v2,stage2) for p in folders]
    order=sorted(rows,key=lambda x:(not x["passed_archive"],x["mae"],x["temporal"],x["fg_projection"]))
    winner=order[0]["sha256"] if order[0]["passed_archive"] else None
    return dict(scope="Previously scored, compressed regression clips. Not new scenes or a model rerun.",
                B=v2["evaluation"]["means"]["B"],V2=get_row(v2),runs=order,selected_sha256=winner)

def controls(v1,v2,current,permanent=None):
    assert_paired(v1,v2)
    assert_paired(current,v2)
    rows=[]
    for run,tag in ((v1,"B"),(v1,"X"),(v2,"X"),(current,"X")):
        scores=dict()
        kinds=Counter(r["source"]["kind"] for r in run["records"])
        if set(kinds)!={"pan","zoom","parallax","limited"} or len(set(kinds.values()))!=1:
            raise ValueError("Unbalanced motion types")
        for kind in ["all",*kinds]:
            selected=[r[tag] for r in run["records"] if kind=="all" or r["source"]["kind"]==kind]
            scores[kind]={}
            for field in ("mae","temporal","fg_projection"):
                avg=[r[field] for r in selected if r[field] is not None]
                scores[kind][field]=mean(avg) if avg else None
            scores[kind]["fg_supported"]=sum(r["fg_projection"] is not None for r in selected)
        rows.append(dict(method="Nearest" if tag=="B" else run["candidate"],results=scores))
    result=dict(scope="Synthetic controls; no new diffusion output.", split=current["split"],runs=rows)
    if current["split"]=="confirmation":
        if permanent is None or permanent["split"]!="permanent" or current["sha256"]!=permanent["sha256"]:
            raise ValueError("Require permanent controls with the same frozen method")
        m=get_row(current)
        old=get_row(v2)
        tests=dict(mean_mae_at_least_tie_V2=m["mae"]<=old["mae"],
                   temporal_not_worse=m["temporal"]<=old["temporal"],
                   projection_not_worse=m["support_clips"]>0 and m["fg_projection"]<=old["fg_projection"],
                   outside_unchanged=m["outside_channels"]==0,
                   permanent_no_edits=all(r["X"]["coverage"]==r["X"]["outside_channels"]==0 and r["changed_not_used"]==0 for r in permanent["records"]))
        result.update(checks=tests,passed_controls=all(tests.values()))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--v2",required=True,type=Path,help="Results folder for the same split")
    cli.add_argument("--stage2",type=Path,default=Path(__file__).resolve().parent/"paired/heldout.json")
    cli.add_argument("--v1",type=Path,help="Pass to score synthetic controls; omit for archive")
    cli.add_argument("--permanent",type=Path)
    cli.add_argument("runs",nargs="+",type=Path)
    args=cli.parse_args()
    if args.v1:
        result=[controls(load_run(args.v1),load_run(args.v2),load_run(run),
                         load_run(args.permanent) if args.permanent else None) for run in args.runs]
    else:
        result=archive(args.runs,args.v2,args.stage2)
    print(json.dumps(result,indent=2,allow_nan=False))
