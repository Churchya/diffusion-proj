"""Check SATR-W decisions on pressure.py's public artificial cases.

This audit records, never changes, co-visible photometric checks.
"""
from pathlib import Path
from hashlib import sha256
import argparse
from collections import defaultdict
import json
from unittest.mock import patch

import numpy as np
from pressure import build
from run_candidate import load_fn


PIN = "464b0f264db5884b95d3dc5433d4e15bd646782ba763c3f5dfd60f59521266b5"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pressure", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    here = Path(__file__).resolve().parent
    if sha256((here/"pressure.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest() != "e8fdaf972c9d96ef3048b2829a0a6a3af6a690b592130b53452e85d97b283a96":
        raise ValueError("Unexpected pressure suite")
    recover = load_fn(here/"witness_residual.py", "recover", PIN)
    import witness_residual as wr

    records = json.loads(a.pressure.read_text(encoding="utf-8"))
    rows = []
    for case in records:
        rgb, mask, b, _, truth = build(case["kind"], case["seed"])
        risks = defaultdict(list)
        original = wr._support
        def watch(frame, *args):
            t = next(t for t, im in enumerate(rgb) if np.shares_memory(frame, im))
            support, risk = original(frame, *args)
            risks[t].append(float(risk))
            return support, risk
        with patch.object(wr, "_support", watch):
            pred, used = recover(rgb, mask, b)
        checks = []
        for t in range(len(mask)):
            q = risks[t]
            risk = float(np.median(q)) if q else None
            checks.append(dict(frame=t, votes=len(q), median_risk=risk,
                strong=sum(v>=.055 for v in q), weak=sum(v<=.015 for v in q),
                gate_if_active=float(np.clip((.065-risk)/.05,0.,1.)) if q else None,
                changed=int(used[t].sum()), support=int(mask[t].sum())))
        mae = float(np.abs(pred.astype(np.int16)-truth)[mask].mean())
        assert abs(mae-case["witness_residual"]["mae"])<1.e-9
        rows.append(dict(kind=case["kind"], seed=case["seed"], mae=mae, checks=checks))
    summary = {}
    for name in dict.fromkeys(r["kind"] for r in rows):
        q = [v for r in rows if r["kind"]==name for v in r["checks"]]
        valid = [v for v in q if v["median_risk"] is not None]
        f = [v["gate_if_active"] for v in valid]
        total_votes = sum(v["votes"] for v in valid)
        summary[name] = dict(frames=len(q), risk_measurable=len(valid),
            votes=total_votes, vetoed_votes=sum(v["strong"] for v in valid),
            full=sum(s==1 for s in f), off=sum(s==0 for s in f),
            damped=sum(0<s<1 for s in f), untouched=sum(not v["changed"] for v in q),
            changed=sum(v["changed"] for v in q), pix=sum(v["support"] for v in q))
        print(name,summary[name],flush=True)
    a.out.write_text(json.dumps(dict(sha256=PIN, records=rows,summary=summary),indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
