"""Study B scorecard: one true target, three supplied masks, paired scene units.

The 32 unseen scenes are not opened by this program without an explicit source
lock for the entire shortlist. See STUDY_B.md for controls and interpretation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import fmean
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS))
if (EXPERIMENTS / "challengers").is_dir():
    sys.path.insert(1, str(EXPERIMENTS / "challengers"))

import numpy as np
from run_candidate import check_fn, digest, load_fn
import robust_controls as fixture

PINS = {
    "robust_controls.py": "accb6ac55ec31b31450b7cbd15d28846bcf48fd3fc1e0b1a9e44b7dcf27dbf87",
    "STUDY_B.md": "d39d611b025452b1f3888aa62e205108b408ade41b37d46e1c84d2ec996d0954",
    "sources.json": "726c90282cead970c3f0added720d81e9d25f08698c953f98f310cc16093f1ec",
    "development_inputs.json": "448595bee8786691f3c6ba74ed22cf87562bc18897ec3667cd4d5ee684eafbd6",
}
FACTORS = ("moving_panel", "variable_light", "strong")


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_fixture():
    for name, sha in PINS.items():
        check(digest(HERE / name) == sha, f"Fixture drift: {name}")
    spec = json.loads((HERE / "sources.json").read_bytes())
    rows = spec["reserved"]
    names = [n for c in rows for n in c["ids"]]
    old = set(spec["previous_ids"])
    check(len(names) == len(set(names)) == 120 and len(old) == 90 and not set(names) & old,
          "Study A/B name collision")
    for split, indices in fixture.SPLITS.items():
        for i in indices:
            c = rows[i]
            check(c["scene"] == f"R_{i:04d}" and c["cell"] == i % 8 and c["split"] == split,
                  "Wrong scene assignment")
            check(sum(int(c[k]) << j for j, k in enumerate(FACTORS)) == c["cell"],
                  "Incorrect factors")
    return rows


def ratio(a, n):
    return a / (3 * n) if n else None


def stats(pred, ref, truth, mask):
    """All sums are integral, including per-frame >1 and >5% decisions."""
    delta = pred.astype(np.int16) - ref
    edit, omit, extra = truth & mask, truth & ~mask, mask & ~truth
    overlap = truth[1:] & truth[:-1]
    n_true = int(truth.sum())
    check(n_true > 0, "Empty true target")
    error = np.abs(delta).sum(axis=-1, dtype=np.int32)
    a, b, c = (int(error[m].sum(dtype=np.int64)) for m in (edit, omit, extra))
    f = np.where(truth, error, 0).sum(axis=(1, 2), dtype=np.int64).tolist()
    check(sum(f) == a + b, "Masked error decomposition failed")
    temporal = int(np.abs(np.diff(delta, axis=0)[overlap]).sum(dtype=np.int64))
    return dict(abs_error=a+b, editable_error=a, omitted_error=b, extra_error=c,
                mae=ratio(a+b, n_true), editable_mae=ratio(a, int(edit.sum())),
                editable_contribution=ratio(a, n_true),
                omitted_contribution=ratio(b, n_true),
                extra_mae=ratio(c, int(extra.sum())),
                temporal_abs_error=temporal, temporal=ratio(temporal, int(overlap.sum())),
                frame_abs_error=f)


def compare(case, mode, d, pred, used):
    mask, truth, b, ref = (d[k] for k in ("mask", "truth", "baseline", "reference"))
    check(np.array_equal(b[~mask], d["raw"][~mask]), "Fixture altered unmarked pixels")
    changed = (pred != b).any(axis=-1)
    exterior = int((changed & ~mask).sum())
    check(not exterior, "Prediction changed pixels outside the supplied mask")
    support_outside = int((used & ~mask).sum())
    changed_without_support = int((changed & ~used).sum())
    check(not (support_outside or changed_without_support), "Inconsistent reported support")
    p = stats(pred, ref, truth, mask)
    q = stats(b, ref, truth, mask)
    check(p["omitted_error"] == q["omitted_error"], "Uneditable error changed")
    frame_n = truth.sum(axis=(1, 2)).tolist()
    count = [v-u > 3*n for v, u, n in zip(p["frame_abs_error"], q["frame_abs_error"], frame_n) if n]
    extra = mask & ~truth
    changed_extra = int((changed & extra).sum())
    return dict(scene=case["scene"], mode=mode, cell=case["cell"],
                true_pixels=int(truth.sum()), supplied_pixels=int(mask.sum()),
                omitted_pixels=int((truth & ~mask).sum()), extra_pixels=int(extra.sum()),
                changed_true=int((changed & truth).sum()), changed_extra=changed_extra,
                changed_outside=exterior, supported=int(used.sum()),
                used_outside=support_outside, changed_not_used=changed_without_support,
                extra_change_abs=int(np.abs(pred[extra].astype(np.int16)-b[extra]).sum()),
                frame_true_pixels=frame_n, overlap_pixels=int((truth[1:] & truth[:-1]).sum()),
                prediction_sha256=fixture.checksum(pred), support_sha256=fixture.checksum(used),
                baseline=q, prediction=p, frames_worse_one=sum(count), frames_scored=len(count),
                severe=bool(20*p["abs_error"] > 21*q["abs_error"]))


def average(values):
    rows = [x for x in values if x is not None]
    return fmean(rows) if rows else None


def group(rows):
    check(rows and len({r["scene"] for r in rows}) == len(rows), "Not a paired scene unit")
    result = {"n": len(rows)}
    for a in ("baseline", "prediction"):
        result[a] = {k: average(r[a][k] for r in rows)
                     for k in ("mae", "editable_mae", "editable_contribution",
                               "omitted_contribution", "extra_mae", "temporal")}
    result["delta_mae"] = result["prediction"]["mae"] - result["baseline"]["mae"]
    result["wins"] = sum(r["prediction"]["abs_error"] < r["baseline"]["abs_error"] for r in rows)
    result["ties"] = sum(r["prediction"]["abs_error"] == r["baseline"]["abs_error"] for r in rows)
    result["severe_scenes"] = [r["scene"] for r in rows if r["severe"]]
    for k in ("frames_worse_one", "frames_scored", "changed_outside", "changed_extra",
              "extra_pixels", "true_pixels", "omitted_pixels", "changed_true"):
        result[k] = sum(r[k] for r in rows)
    for k in ("overlap_pixels", "extra_pixels"):
        result["scenes_with_"+k] = sum(r[k] > 0 for r in rows)
    result["scenes_with_editable"] = sum(r["true_pixels"] > r["omitted_pixels"] for r in rows)
    result["changed_extra_fraction"] = average(
        r["changed_extra"]/r["extra_pixels"] if r["extra_pixels"] else None for r in rows)
    result["extra_change_mae"] = average(ratio(r["extra_change_abs"], r["extra_pixels"]) for r in rows)
    result["omitted_fraction"] = average(r["omitted_pixels"]/r["true_pixels"] for r in rows)
    return result


def aggregate(rows, split):
    expected = [f"R_{i:04d}" for i in fixture.SPLITS[split]]
    out = {}
    for mode in fixture.MODES:
        rs = [r for r in rows if r["mode"] == mode]
        check([r["scene"] for r in rs] == expected, "Incomplete paired inputs")
        factors = {f"{k}={v}": group([r for r in rs if (r["cell"] >> i) & 1 == v])
                   for i, k in enumerate(FACTORS) for v in range(2)}
        cells = {str(j): group([r for r in rs if r["cell"] == j]) for j in range(8)}
        out[mode] = {"overall": group(rs), "factors": factors, "cells": cells}
    return out


def sealed_jobs():
    """Each candidate is pinned together with scorer, controls and siblings."""
    seal = HERE / "STUDY_B_LOCK.json"
    check(seal.is_file(), "Study B confirmation is closed; no lock")
    spec = json.loads(seal.read_bytes())
    check(spec["locked"] is True and spec["splits"] == ["validation", "confirmation"],
          "Invalid Study B lock")
    for p, h in spec["files"].items():
        check(digest(HERE / p) == h, f"Locked file drift: {p}")
    check(spec["files"]["evaluate_b.py"] == digest(Path(__file__)), "Scorer is not locked")
    check(all(spec["files"][k] == v for k, v in PINS.items()), "Fixture is not locked")
    return spec["methods"]


def run(args):
    cases = verify_fixture()
    pinned = {"module": args.module.name, "sha256": args.sha256, "function": args.fn}
    if args.split == "confirmation":
        jobs = sealed_jobs()
        check(any(j["sha256"] == args.sha256 and j["fn"] == args.fn and
                  (HERE / j["module"]).resolve() == args.module.resolve() for j in jobs.values()),
              "This implementation was not shortlisted")
    expected = json.loads((HERE / "development_inputs.json").read_bytes())
    fn = load_fn(args.module.resolve(), args.fn, args.sha256)
    args.out.mkdir(parents=True, exist_ok=False)
    records, inputs = [], {}
    for idx in fixture.SPLITS[args.split]:
        case = cases[idx]
        cid = case["scene"]
        for mode, d in fixture.build(args.corne, case):
            key = cid + "_" + mode
            inputs[key] = d["meta"]
            if args.split == "validation":
                check(expected[key] == d["meta"], f"Development input drift: {key}")
            pred, used, _ = check_fn(fn, d["raw"], d["mask"], d["baseline"])
            row = compare(case, mode, d, pred, used)
            records.append(row)
            if args.save:
                np.savez_compressed(args.out / (key+".npz"), pred=pred, used=used, frames=d["frames"])
            print(key, f"{row['baseline']['mae']:.5f} -> {row['prediction']['mae']:.5f}", flush=True)
    for i in range(0, len(records), 3):
        for k in ("reference_sha256", "truth_sha256", "raw_sha256"):
            check(len({m[k] for m in list(inputs.values())[i:i+3]}) == 1, "Different matched scene")
    write(args.out / "inputs.json", inputs)
    write(args.out / "result.json", dict(schema=1, split=args.split, candidate=pinned,
          scorer_sha256=digest(Path(__file__)), inputs_sha256=digest(args.out/"inputs.json"),
          summary=aggregate(records, args.split), records=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True, type=Path)
    parser.add_argument("--fn", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--corne", required=True, type=Path)
    parser.add_argument("--split", default="validation", choices=list(fixture.SPLITS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--save", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
