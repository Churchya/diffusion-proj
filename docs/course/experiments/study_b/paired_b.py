"""Study B: verified, paired scene-weighted comparisons; no image reads."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import fmean

import evaluate_b as ev
import numpy as np

REPS = 20_000
SEED = 202612150430
MODES = ev.fixture.MODES
N_FRAMES = ev.fixture.T


def check_record(row):
    """Rebuild all error rates and strict decisions from integer numerators."""
    counts = row["frame_true_pixels"]
    true, n = row["true_pixels"], row["supplied_pixels"]
    edit = true - row["omitted_pixels"]
    extra = row["extra_pixels"]
    ev.check(len(counts) == N_FRAMES and true == sum(counts) > 0, "Frame denominator")
    ev.check(min(edit, extra, row["omitted_pixels"]) >= 0 and n == edit+extra, "Area identity")
    ev.check(0 <= row["changed_true"] <= edit and 0 <= row["changed_extra"] <= extra,
             "Impossible change count")
    ev.check(row["changed_outside"] == row["changed_not_used"] == row["used_outside"] == 0 and
             row["changed_true"]+row["changed_extra"] <= row["supported"] <= n, "Support")
    if row["mode"] != "dilated":
        ev.check(extra == 0, "Unexpected extra pixels")
    if row["mode"] != "eroded":
        ev.check(row["omitted_pixels"] == 0, "Unexpected omitted pixels")
    p, b = row["prediction"], row["baseline"]
    for method in (p, b):
        errs = method["frame_abs_error"]
        a, u = method["editable_error"], method["omitted_error"]
        ev.check(len(errs) == len(counts) and sum(errs) == method["abs_error"] == a+u,
                 "Error decomposition")
        ev.check(all(0 <= e <= 765*t for e, t in zip(errs, counts)), "Frame error")
        for name, v, pixels in (
                ("mae", a+u, true), ("editable_mae", a, edit),
                ("editable_contribution", a, true), ("omitted_contribution", u, true),
                ("extra_mae", method["extra_error"], extra),
                ("temporal", method["temporal_abs_error"], row["overlap_pixels"])):
            ev.check(method[name] == ev.ratio(v, pixels), "Rate mismatch: "+name)
    ev.check(p["omitted_error"] == b["omitted_error"], "Omitted pixels changed")
    ev.check(row["severe"] == (20*p["abs_error"] > 21*b["abs_error"]), "Severe flag")
    worse = sum(e-o > 3*c for e, o, c in zip(p["frame_abs_error"], b["frame_abs_error"], counts))
    ev.check(row["frames_worse_one"] == worse and row["frames_scored"] == sum(c>0 for c in counts),
             "Frame count mismatch")


def check_result(obj, split):
    cases = ev.verify_fixture()
    ev.check(obj["schema"] == 1 and obj["split"] == split, "Unexpected run")
    ev.check(obj["scorer_sha256"] == ev.digest(Path(ev.__file__)), "Scorer mismatch")
    rows = obj["records"]
    expected = [(cases[i]["scene"], m, cases[i]["cell"])
                for i in ev.fixture.SPLITS[split] for m in MODES]
    ev.check([(r["scene"],r["mode"],r["cell"]) for r in rows] == expected, "Missing scenes")
    for r in rows:
        check_record(r)
    ev.check(ev.aggregate(rows, split) == obj["summary"], "Recomputed scene aggregates differ")
    return rows


def verify_inputs(meta, split):
    """Check frozen source identities, hashes, donor declarations and match across masks."""
    cases = ev.verify_fixture()
    keys = set()
    for i in ev.fixture.SPLITS[split]:
        case = cases[i]
        a, b, c = case["ids"]
        files = {"bg/"+a, "bg/"+b, "shot/"+c, "mask_sam/"+c}
        trio = []
        for mode in MODES:
            key = case["scene"]+"_"+mode
            keys.add(key)
            entry = meta[key]
            trio.append(entry)
            ev.check(set(entry["source_sha256"]) == files, "Unexpected source")
            for h in [entry[k+"_sha256"] for k in ("mask","raw","truth","baseline","reference")] + \
                        list(entry["source_sha256"].values()):
                ev.check(len(h)==64 and bytes.fromhex(h), "Missing SHA-256")
            audit = entry["donor_counts"]
            ev.check(audit["spatial_grid"] == N_FRAMES * ev.fixture.H * ev.fixture.W, "Spatial audit")
            ev.check(case["strong"] or audit["temporal_samples"] == audit["no_temporal_support"] == 0,
                     "Temporal donor used under spatial eraser")
        for k in ("source_sha256","raw_sha256","reference_sha256","truth_sha256"):
            ev.check(trio[0][k] == trio[1][k] == trio[2][k], "Mismatched scene")
        ev.check(trio[0]["truth_sha256"] == trio[0]["mask_sha256"], "Not a true mask")
    ev.check(keys == set(meta), "Missing inputs")


def read_runs(root: Path, names, split):
    data = {}
    source = None
    for name in names:
        base = root / name
        obj = json.loads((base/"result.json").read_bytes())
        path = base / "inputs.json"
        if not path.exists():
            path = root / "inputs.json"  # optional shared release copy
        ev.check(ev.digest(path) == obj["inputs_sha256"], "Input hash mismatch")
        if source is None:
            source = obj["inputs_sha256"]
            meta = json.loads(path.read_bytes())
            verify_inputs(meta, split)
            if split == "validation":
                ev.check(meta == json.loads((ev.HERE/"development_inputs.json").read_bytes()),
                         "Open fixture changed")
        ev.check(obj["inputs_sha256"] == source, "Unpaired method inputs")
        data[name] = check_result(obj, split)
    ev.check("guard" in data, "SATR-G not present")
    keys = ("scene", "cell", "mode", "true_pixels", "omitted_pixels", "extra_pixels",
            "frame_true_pixels", "overlap_pixels", "baseline")
    for rows in data.values():
        for row, ref in zip(rows,data["guard"]):
            ev.check(all(row[k]==ref[k] for k in keys), "Different baseline or denominator")
    return data, source


@lru_cache(maxsize=1)
def indices():
    # [repetition, cell, draw]; indices in each cell refer to ascending scene numbers.
    return np.random.Generator(np.random.PCG64(SEED)).integers(0,4,size=(REPS,8,4),dtype=np.int64)


def bootstrap_sha256():
    return hashlib.sha256(indices().astype("<i8", copy=False).tobytes()).hexdigest()


def interval(delta, cells, split):
    """Resample whole scenes with common draws. No row/sequence/frame bootstrap."""
    if split != "confirmation":
        return None, None
    pair = defaultdict(list)
    for v, cell in zip(delta,cells):
        pair[cell].append(v)
    ev.check(all(len(row) == 4 for row in pair.values()), "Expected four scenes/cell")
    total = np.zeros(REPS)
    for cell, values in sorted(pair.items()):
        total += np.array(values, dtype=np.float64)[indices()[:,cell,:]].sum(axis=1)
    return tuple(np.quantile(total/len(delta), [.025,.975], method="linear").tolist())


def groups():
    yield "all", list(range(8))
    for i,k in enumerate(ev.FACTORS):
        for v in (0,1):
            yield f"{k}={v}", [c for c in range(8) if (c>>i)&1 == v]
    for c in range(8):
        yield f"cell={c}", [c]


def describe(rows, anchor, split):
    n = len(rows)
    cells = [r["cell"] for r in rows]
    baseline = [r["baseline"]["mae"] for r in rows]
    pred = [r["prediction"]["mae"] for r in rows]
    g = [r["prediction"]["mae"] for r in anchor]
    db = [a-b for a,b in zip(pred,baseline)]
    dg = [a-b for a,b in zip(pred,g)]
    lo, hi = interval(db,cells,split)
    glo, ghi = interval(dg,cells,split)
    s = ev.group(rows)
    zeros = [d for d,b in zip(db,baseline) if b == 0]
    actual = [r["changed_true"]+r["changed_extra"] for r in rows]
    return dict(n=n, B=fmean(baseline), candidate=fmean(pred), G=fmean(g), delta_B=fmean(db),
                low_B=lo, high_B=hi, delta_G=fmean(dg), low_G=glo, high_G=ghi,
                wins=s["wins"], ties=s["ties"], losses=n-s["wins"]-s["ties"],
                worst_delta_B=max(db), severe=len(s["severe_scenes"]),
                abs_gt_1=sum(r["prediction"]["abs_error"]-r["baseline"]["abs_error"] >
                             3*r["true_pixels"] for r in rows),
                zero_B=len(zeros), zero_B_worse=sum(v>0 for v in zeros),
                zero_B_max_delta=max(zeros,default=None),
                empty_masks=sum(r["supplied_pixels"]==0 for r in rows),
                declared_abstain=sum(r["supported"]==0 and r["supplied_pixels"]>0 for r in rows),
                identity=sum(v==0 for v in actual), changed_outside=s["changed_outside"],
                editable_n=s["scenes_with_editable"], editable_B=s["baseline"]["editable_mae"],
                editable=s["prediction"]["editable_mae"], omit_fraction=s["omitted_fraction"],
                omit_contrib=s["prediction"]["omitted_contribution"],
                extra_n=s["scenes_with_extra_pixels"], extra_B=s["baseline"]["extra_mae"],
                extra=s["prediction"]["extra_mae"], extra_change=s["extra_change_mae"],
                extra_changed_fraction=s["changed_extra_fraction"],
                temporal_n=s["scenes_with_overlap_pixels"], temporal_B=s["baseline"]["temporal"],
                temporal=s["prediction"]["temporal"],
                frames=s["frames_scored"], frames_worse_one=s["frames_worse_one"])


def summary(data,split):
    out = []
    for name,rows in data.items():
        for mode in MODES:
            for label,cells in groups():
                def subset(items):
                    return [r for r in items if r["mode"]==mode and r["cell"] in cells]
                result = describe(subset(rows),subset(data["guard"]),split)
                out.append({"method":name, "mode":mode, "group":label, **result})
    return out


def write_table(path, rows):
    with path.open("x", encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="validation", choices=list(ev.fixture.SPLITS))
    a = p.parse_args()
    data, inputs = read_runs(a.root,a.names,a.split)
    if a.split == "confirmation":
        ev.check(a.names == list(ev.sealed_jobs()), "Missing locked methods")
    scores = summary(data,a.split)
    write_table(a.out,scores)
    print("Input manifest:",inputs, "paired PCG64 indices:",bootstrap_sha256())
    for r in scores:
        if r["group"]=="all":
            print(r["method"], r["mode"], f"n={r['n']} ΔB={r['delta_B']:+.4f}",
                  "abstain:",r["declared_abstain"],"unchanged:",r["identity"])


if __name__=="__main__":
    main()
