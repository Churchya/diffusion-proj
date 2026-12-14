"""Replay the post-archive comparison or check recorded results, without model weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
KIT = HERE / "challengers"
RESULTS = KIT / "results"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    # Text sources and CSV may have passed through a Windows checkout.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_manifest():
    catalogue = read(KIT / "methods.json")
    for name,expected in catalogue["files"].items():
        path = (HERE / name).resolve()
        if not path.is_relative_to(HERE) or sha(path) != expected:
            raise ValueError(f"Source differs from the recorded version: {name}")
    for name,spec in catalogue["methods"].items():
        if catalogue["files"][spec["source"]] != spec["sha256"]:
            raise ValueError(f"Method digest mismatch: {name}")
    return catalogue


def verify():
    """No MP4, CUDA, CORNE or network needed. Check files before arithmetic."""
    manifest = check_manifest()
    record = read(RESULTS / "index.json")
    for name,expected in record["files"].items():
        path = (RESULTS/name).resolve()
        if not path.is_relative_to(RESULTS) or sha(path) != expected:
            raise ValueError(f"Evidence differs: {name}")
    from assess_candidates import archive, load_run, controls
    scores = {}
    for branch in record["runs"]:
        label,split = branch.split("-",1)
        doc = load_run(RESULTS / branch)
        method = manifest["methods"][label]
        if (doc["sha256"] != method["sha256"] or doc["split"] != split or
                doc["candidate"] != Path(method["source"]).name + ":" + method["function"] or
                doc["evaluator_sha256"] != manifest["files"]["run_candidate.py"]):
            raise ValueError(f"Run metadata differs: {branch}")
        scores[branch] = doc
    folders = [RESULTS/f"{name}-archive" for name in record["challengers"]]
    a = archive(folders, RESULTS/"v2-archive", HERE/"paired/heldout.json")
    expected = read(RESULTS/"archive.json")
    if a != expected:
        raise ValueError("Recomputed archive checks differ")
    primary = record.get("primary")
    if primary and a["selected_sha256"] != manifest["methods"][primary]["sha256"]:
        raise ValueError("Selection disagrees with the archived ranking")
    for name in record.get("confirmed",[]):
        value = controls(scores["v1-confirmation"],scores["v2-confirmation"],
                         scores[name+"-confirmation"],scores[name+"-permanent"])
        if value != read(RESULTS / (name+"-controls.json")):
            raise ValueError(f"Confirmation controls disagree: {name}")
    print(f"Verified {len(scores)} runs, {len(folders)} screened candidates.")
    print("Archive ranking (post hoc; not a raw video test)")
    for row in a["runs"]:
        print(f"{row['method']:42}  {row['mae']:7.4f}  "
              f"{row['gain_vs_B_pct']:+6.2f}%  "
              f"{'pass' if row['passed_archive'] else 'fail'}")


def load_method(spec):
    from run_candidate import load_fn
    return load_fn(HERE/spec["source"], spec["function"], spec["sha256"])


def smoke(spec):
    """Small generated moving object. No external files, network, or model."""
    method = load_method(spec)
    from run_candidate import run_clip
    import numpy as np
    sys.path.insert(1,str(KIT))
    from pressure import build
    for kind in ("clean_ghost", "permanent"):
        src,mask,old,_,ref = build(kind,seed=1047,count=7)
        data = dict(overlay=src, mask=mask, baseline=old, reference=ref,
                    frames=np.arange(len(mask)))
        r,_ = run_clip(method,data,kind,None,False)
        if r["X"]["outside_channels"] or r["changed_not_used"]:
            raise ValueError("Unexpected change outside the declared region")
        print(f"{kind}: simulated mask MAE {r['B']['mae']:.4f} -> {r['X']['mae']:.4f}; "
              f"{r['X']['outside_channels']} exterior channel changes")
    print("Generated-data wiring check only; not an OSOR result.")


def synthetic(args, spec):
    # Reuse the sealed sequence IDs. The scoring machine had the upstream
    # shots except 000111.png. A complete 219-file checkout must be usable too.
    from run_candidate import run_clip, summarize, digest
    from control_sequences import construct, SPLITS
    scheme = read(KIT/"controls.json")
    fn = load_method(spec)
    args.out.mkdir(parents=True, exist_ok=False)
    records,rows=[],[]
    for i in SPLITS[args.split]:
        bg,fg = scheme["pairs"][i]
        d = construct(args.corne,bg,fg,i)
        for filename,actual in d["source"]["source_sha256"].items():
            expected = scheme.get("file_hashes",{}).get(filename)
            if expected is not None and expected != actual:
                raise ValueError(f"CORNE source mismatch: {filename}")
        name = f"C_{i:04d}"
        r,frames=run_clip(fn,d,name,args.out,args.save)
        records.append(r)
        rows.extend(frames)
        print(name,r["X"]["mae"],flush=True)
    with (args.out/"per_frame.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    result = dict(split=args.split, candidate=Path(spec["source"]).name+":"+spec["function"],
                  sha256=spec["sha256"], evaluation=summarize(records,rows), records=records,
                  evaluator_sha256=digest(HERE/"run_candidate.py"))
    (args.out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                                        encoding="utf8")
    print("Synthetic control MAE:",result["evaluation"]["means"]["X"]["mae"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify",help="Audit published evidence, including per-frame totals")
    methods = read(KIT/"methods.json")["methods"]
    smoke_cli = sub.add_parser("smoke",help="Generated 7-frame test; no media needed")
    smoke_cli.add_argument("method", choices=methods)
    run = sub.add_parser("run",help="Replay a fixed candidate without overwriting a run")
    run.add_argument("method",choices=methods)
    run.add_argument("split",choices=("archive","dev","validation","confirmation","permanent"))
    run.add_argument("--out",type=Path,required=True)
    run.add_argument("--save",action="store_true",help="Keep predictions for synchronized crops")
    run.add_argument("--examples",type=Path,default=Path("examples/prove_m"))
    run.add_argument("--corne",type=Path,default=Path("assets/corne"))
    args=parser.parse_args()
    if args.action=="verify":
        verify()
        return
    spec=check_manifest()["methods"][args.method]
    if args.action=="smoke":
        smoke(spec)
        return
    if args.split not in ("archive","dev"):
        synthetic(args,spec)
        return
    from run_candidate import main as run_candidate
    sys.argv=[sys.argv[0],"--module",str(HERE/spec["source"]),"--fn",spec["function"],
              "--sha256",spec["sha256"],"--split",args.split,"--out",str(args.out),
              "--examples",str(args.examples)] + (["--save"] if args.save else [])
    run_candidate()


if __name__=="__main__":
    main()
