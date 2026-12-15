"""Replay or verify the bounded Study B/C stress appendix.

Never downloads data, edits first readouts or invokes a diffusion model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import evaluate_b as ev
import paired_b as paired
import stress

HERE = ev.HERE
LOCK = HERE/"STUDY_B_LOCK.json"
EVIDENCE = HERE/"evidence"
FIXTURE_SHA = "10e41f3f8c32fab6039a23e3923272a18dbb3a8338dcabf5e7b816eb1ba6ef58"


def check_lock():
    ev.check(ev.digest(HERE/"FIXTURE_PINS.json") == FIXTURE_SHA, "Unknown fixture")
    known = json.loads((HERE/"FIXTURE_PINS.json").read_bytes())
    for p,h in known.items():
        ev.check(ev.digest(HERE/p) == h, "Invalid generator/scorer: "+p)
    cases = ev.verify_fixture()
    ev.check(len(cases)==40, "Missing fixture case")
    lock = json.loads(LOCK.read_bytes())
    jobs = ev.sealed_jobs()
    ev.check(set(known.items()) <= set(lock["files"].items()),"Incomplete source lock")
    ev.check(lock["files"]["study.py"] == ev.digest(Path(__file__)), "Runner changed")
    ev.check(set(("guard","illum","w2","v2")) <= jobs.keys() and len(jobs)<=8, "Wrong shortlist")
    for name,j in jobs.items():
        ev.check(j["sha256"]==lock["files"][j["module"]], "Unpinned method: "+name)
        ev.check(j["module"].endswith(".py") and j["fn"].isidentifier(), "Invalid method")
    ev.check(lock["bootstrap"] == dict(seed=paired.SEED, draws=paired.REPS,
             index_sha256=paired.bootstrap_sha256()), "Wrong confidence indices")
    return jobs


def run_one(subset,name,job,out,corne):
    if subset=="procedural":
        command = ["stress.py","--name",name]
    else:
        command = ["evaluate_b.py", "--split",subset,"--corne",str(corne),
                   "--module",job["module"],"--fn",job["fn"],"--sha256",job["sha256"]]
    result = out/subset/name
    log = out/"logs"/(subset+"_"+name+".log")
    with log.open("xb") as f:
        status = subprocess.run([sys.executable,"-B",*command,"--out",str(result)],
                  cwd=HERE,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
    return dict(method=name,split=subset,exit=status)


def replay(args):
    jobs = check_lock()
    if args.only != "procedural":
        ev.check(args.corne and args.corne.is_dir(),"Set --corne to the extracted CORNE folder")
    corne = args.corne.resolve() if args.corne else None
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/"logs").mkdir()
    splits = [args.only] if args.only else ["validation","confirmation","procedural"]
    ev.write(out/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),
          lock=ev.digest(LOCK), splits=splits, names=list(jobs),workers=args.workers))
    status = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        queue = [pool.submit(run_one,s,n,j,out,corne) for s in splits for n,j in jobs.items()]
        for future in as_completed(queue):
            result=future.result()
            print(result,flush=True)
            status.append(result)
    ev.write(out/"status.json",status)
    ev.check(not any(r["exit"] for r in status),"Incomplete replay; inspect logs. Do not cherry-pick")
    check_lock()
    for split in splits:
        summarize(out,split,list(jobs),out/(split+".csv"))
    print("Complete:",out)


def procedural(directory,names):
    jobs = check_lock()
    table = []
    paired_rows = None
    keys = ("seed","condition","fill","target","outside","outside_error","initial_error")
    for name in names:
        r = json.loads((directory/name/"result.json").read_bytes())
        ev.check(r["name"] == name and r["sha256"] == jobs[name]["sha256"],
                 "Method identity mismatch")
        ev.check(r["diagnostic"]=="C" and r["schema"]==1, "Diagnostic format")
        rows = r["records"]
        summary = stress.aggregate(rows)
        ev.check(summary == r["summary"], "Procedural summary mismatch")
        values = [[row[k] for k in keys] for row in rows]
        if paired_rows is None:
            paired_rows = values
        ev.check(values == paired_rows,"Different procedural erasure or scene")
        for test in ("recovery","perfect_input_damage","cross_cut_dependence"):
            data = summary[test]
            if test=="cross_cut_dependence":
                data = {"cut_swap":data}
            for condition,metrics in data.items():
                table.append(dict(method=name,test=test,condition=condition,**metrics))
    fields = list(dict.fromkeys(k for row in table for k in row))
    return [{k:r.get(k) for k in fields} for r in table]


def summarize(root,split,names,path):
    jobs = check_lock()
    if split=="procedural":
        scores=procedural(root/split,names)
    else:
        data, _ = paired.read_runs(root/split,names,split)
        for n in names:
            obj = json.loads((root/split/n/"result.json").read_bytes())
            j=jobs[n]
            ev.check(obj["candidate"] == dict(module=Path(j["module"]).name,
                     function=j["fn"],sha256=j["sha256"]), "Unpaired candidate")
        scores=paired.summary(data,split)
    paired.write_table(path,scores)
    return scores


def verify(root):
    names=list(check_lock())
    pins = json.loads((root/"checksums.json").read_bytes())
    ev.check(pins["lock"] == ev.digest(LOCK),"Results refer to a different lock")
    for rel,sha in pins["files"].items():
        ev.check(ev.digest(root/rel)==sha, "Evidence mismatch: "+rel)
    with TemporaryDirectory(prefix="paired-readout-") as tmp:
        for s in ("validation","confirmation","procedural"):
            new = Path(tmp)/(s+".csv")
            table = summarize(root,s,names,new)
            ev.check(ev.digest(new)==ev.digest(root/new.name), "Table differs: "+s)
            print("Verified",s,len(table),"rows")
            if s=="confirmation":
                for r in table:
                    if r["group"]=="all" and r["mode"]=="exact":
                        print(f"{r['method']:14} MAE {r['B']:.4f} to {r['candidate']:.4f}",
                              f"paired delta [{r['low_B']:.4f}, {r['high_B']:.4f}]",
                              f"declared abstentions {r['declared_abstain']}/{r['n']}")
    print("OK: 32 independent three-asset scene groups, three paired mask variants;",
          "four procedural worlds; no new inference.")


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("verify",help="Validate the packaged first readout without image files")
    sub.add_parser("lock",help="Validate method and harness hashes without scoring")
    r=sub.add_parser("replay",help="Recompute into a NEW output directory")
    r.add_argument("--corne",type=Path,help="CORNE root (shot, mask_sam, bg)")
    r.add_argument("--out",type=Path,required=True)
    r.add_argument("--only",choices=("validation","confirmation","procedural"))
    r.add_argument("--workers",type=int,choices=(1,2),default=1)
    a=p.parse_args()
    if a.command=="verify":
        verify(EVIDENCE)
    elif a.command=="lock":
        print("Verified source lock:",", ".join(check_lock()))
    else:
        replay(a)


if __name__=="__main__":
    cli()
