"""Descriptive Study C, scored only after the joint source lock. No files or video needed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean

import evaluate_b as ev
import numpy as np
import stress_fixture as sim


def record(sample, pred, supported, earlier):
    seed, condition, fill, raw, mask, base, ref, _ = sample
    change = (pred != base).any(axis=-1)
    ev.check(not (change & ~mask).any() and not (supported & ~mask).any() and
             not (change & ~supported).any(), "Support/exterior contract")
    ev.check(np.array_equal(base[~mask], raw[~mask]), "Initial fill damaged the exterior")
    def error(image, region):
        return int(np.abs(image[region].astype(np.int16)-ref[region]).sum(dtype=np.int64))
    n = int(mask.sum())
    row = dict(seed=seed, condition=condition, fill=fill, target=n, outside=mask.size-n,
               outside_error=error(pred,~mask), changed_outside=0,
               supported=int(supported.sum()), changed=int(change.sum()),
               prediction=sim.digest(pred), support=sim.digest(supported),
               abs_error=error(pred,mask), initial_error=error(base,mask))
    if fill=="perfect":
        ev.check(row["initial_error"]==0, "Identity control is not perfect")
    if fill=="swap":
        post = mask[sim.CUT:]
        p = pred[sim.CUT:][post].astype(np.int16)
        difference = np.abs(p-earlier[sim.CUT:][post])
        row.update(post_n=int(post.sum()),post_delta_abs=int(difference.sum()),
                   post_changed=int((difference>0).any(axis=1).sum()),
                   post_gt_three=int((difference>3).any(axis=1).sum()))
    return row


def aggregate(records):
    expected = [(s,c,f) for s in sim.SEEDS for c in sim.CONDITIONS
                for f in (*sim.FILLS,"swap") if f!="swap" or c=="cut"]
    ev.check([(r["seed"],r["condition"],r["fill"]) for r in records]==expected,
             "Missing intervention")
    for r in records:
        ev.check(0<=r["changed"]<=r["supported"]<=r["target"] and
                 r["outside"]+r["target"]==sim.H*sim.W*sim.N and r["changed_outside"]==0,
                 "Invalid support")
        if r["fill"]=="perfect":
            ev.check(r["initial_error"]==0, "Invalid negative control")
    out = {"recovery":{}, "perfect_input_damage":{}, "cross_cut_dependence":{}}
    for condition in sim.CONDITIONS:
        for label in sim.FILLS:
            rows = [r for r in records if r["condition"]==condition and r["fill"]==label]
            avg = lambda field: fmean(ev.ratio(r[field],r["target"]) for r in rows)
            p,b = avg("abs_error"),avg("initial_error")
            data = dict(worlds=len(rows),mae=p,exterior_error=fmean(
                        ev.ratio(r["outside_error"],r["outside"]) for r in rows),
                        identity=sum(r["changed"]==0 for r in rows),
                        abstained=sum(r["supported"]==0 for r in rows),
                        worse_gt_one=sum(r["abs_error"]-r["initial_error"]>3*r["target"]
                                         for r in rows))
            if label=="perfect":
                out["perfect_input_damage"][condition] = data
            else:
                data.update(initial=b,delta=p-b)
                out["recovery"][condition+"_"+label] = data
    swaps = [r for r in records if r["fill"]=="swap"]
    out["cross_cut_dependence"] = dict(
        worlds=len(swaps), influenced=sum(r["post_changed"]>0 for r in swaps),
        post_mae=fmean(ev.ratio(r["post_delta_abs"],r["post_n"]) for r in swaps),
        post_fraction=fmean(r["post_changed"]/r["post_n"] for r in swaps),
        post_gt_three_fraction=fmean(r["post_gt_three"]/r["post_n"] for r in swaps))
    return out


def run(name,out):
    job = ev.sealed_jobs()[name]
    fn = ev.load_fn(ev.HERE/job["module"],job["fn"],job["sha256"])
    manifest = json.loads((ev.HERE/"procedural_inputs.json").read_bytes())
    out.mkdir(parents=True,exist_ok=False)
    rows,previous = [],None
    for i,item in enumerate(sim.generate()):
        ev.check(sim.metadata(item)==manifest[i], "Procedural fixture differs")
        seed,condition,fill,raw,mask,base,_,_ = item
        pred,support,_ = ev.check_fn(fn,raw,mask,base)
        rows.append(record(item,pred,support,previous))
        if condition=="cut" and fill=="camera":
            previous = pred.copy()
        if fill=="swap":
            print("Verified world",seed,flush=True)
            previous = None
    ev.check(len(rows)==len(manifest),"Partial run")
    ev.write(out/"result.json",dict(schema=1, diagnostic="C", name=name,
             sha256=job["sha256"], records=rows, summary=aggregate(rows)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.name,args.out)
