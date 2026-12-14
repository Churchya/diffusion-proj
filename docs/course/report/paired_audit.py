"""Independent checks for the optional background retrieval study, not a model rerun."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

METHODS = ("B", "V1", "V2")
HELDOUT = [f"M_{i:04d}" for i in (1, 2, 3, 4, 5, 6, 7, 13, 38)]
DEVELOPMENT = ["M_0008", "M_0017"]
OMIT = {0, 20, 40, 60, 80}


def check(test, message):
    if not test:
        raise ValueError(message)


def paired(directory: Path, split: str):
    """Rebuild the per-clip metrics from the frame-level L1 and area records."""
    heldout = split == "heldout"
    clips = HELDOUT if heldout else DEVELOPMENT
    frames = [i for i in range(81) if not heldout or i not in OMIT]
    doc = json.loads((directory / f"{split}.json").read_text(encoding="utf-8"))
    check(doc["split"] == split and doc["total_frames"] == len(frames) * len(clips), split)
    records = {r["clip"]: r for r in doc["records"]}
    grouped = defaultdict(list)
    with (directory / f"{split}.csv").open(encoding="utf-8", newline="") as src:
        for r in csv.DictReader(src):
            clip = r.pop("clip")
            grouped[clip].append({key: int(value) for key, value in r.items()})
    check(len(doc["records"]) == len(clips) and sorted(records) == sorted(grouped) == clips,
          f"Unexpected {split} split")
    for clip, rows in grouped.items():
        stats = records[clip]
        check([r["frame"] for r in rows] == frames and len(rows) == stats["frames"], f"{clip} times")
        for i, r in enumerate(rows):
            prev = rows[i-1] if i and rows[i-1]["frame"]+1 == r["frame"] else None
            max_overlap = min(r["mask_pixels"], prev["mask_pixels"]) if prev else 0
            check(0 <= r["adjacent_overlap"] <= max_overlap, f"{clip} time gap")
            for k in METHODS:
                check(0 <= r[k+"_l1"] <= 765*r["mask_pixels"] and
                      0 <= r[k+"_temporal_l1"] <= 1530*r["adjacent_overlap"] and
                      0 <= r[k+"_reused"] <= r["mask_pixels"], f"{clip} invalid area or L1")
        n = sum(r["mask_pixels"] for r in rows)
        overlap = sum(r["adjacent_overlap"] for r in rows)
        scored = [r for r in rows if r["mask_pixels"]]
        check(n == stats["mask_pixels"] > 0 and overlap == stats["overlap_pixels"] > 0 and
              len(scored) == stats["scored"], f"{clip} split areas")
        for k in METHODS:
            m = stats[k]
            for suffix, key, divisor in (("_l1", "mae", 3*n), ("_temporal_l1", "temporal", 3*overlap),
                                         ("_reused", "coverage", n)):
                value = sum(r[k+suffix] for r in rows) / divisor
                check(math.isclose(value, m[key], abs_tol=1e-8), f"{clip}/{k}/{key}")
            delta = [r[k + "_l1"] - r["B_l1"] for r in scored]
            check(sum(d > 0 for d in delta) == m["worse"] and
                  sum(d < 0 for d in delta) == m["better"] and delta.count(0) == m["tied"] and
                  sum(d > 3*r["mask_pixels"] for d, r in zip(delta, scored)) == m["worse_over_one"],
                  f"{clip}/{k} paired counts")
            check(m["outside_channels"] == 0, f"{clip}/{k} outside-mask change reported")
    return records, grouped, doc


def heldout_macros(directory: Path):
    records, _, doc = paired(directory, "heldout")
    clips = list(records.values())
    check(sum(c["scored"] for c in clips) == 661 and records["M_0003"]["scored"] == 53,
          "Unexpected count of empty masks")
    table = []
    means = doc["evaluation"]["means"]
    for k, label in zip(METHODS, ("存档输出", "V1 整数平移", "V2 亚像素配准")):
        m = means[k]
        for field in ("mae", "temporal", "coverage"):
            check(math.isclose(m[field], fmean(c[k][field] for c in clips), abs_tol=1e-8), k+"/"+field)
        for field in ("better", "tied", "worse", "worse_over_one"):
            check(m[field] == sum(c[k][field] for c in clips), k+"/"+field)
        # Baseline is the reference method, so pairwise counts are not applicable.
        coverage = f"{100*m['coverage']:.2f}" + r"\%" if k != "B" else "--"
        count = str(m["worse_over_one"]) if k != "B" else "--"
        table.append(" & ".join([label, f"{m['mae']:.3f}", f"{m['temporal']:.3f}",
                                 coverage, count]) + r" \\")
    b, first, second = [means[k] for k in METHODS]
    gains = {i: r["B"]["mae"] - r["V2"]["mae"] for i, r in records.items()}
    hits = sum(r["V2"]["mae"] <= .99*r["B"]["mae"] for r in clips)
    checks = (
        second["mae"] <= .95*b["mae"], second["mae"] < first["mae"], hits >= 5,
        second["temporal"] <= min(b["temporal"], first["temporal"]),
        all(r["V2"]["mae"] <= 1.05*r["B"]["mae"] for r in clips),
        all(r["V2"]["worse_over_one"] <= .1*r["scored"] for r in clips),
        sum(r["V2"]["outside_channels"] for r in clips) == 0,
    )
    check(checks == (False, True, False, True, True, True, True) and hits == 3 and
          not doc["evaluation"]["passed"], "Unexpected held-out decision; revise the report")
    rest = [r for r in clips if r["clip"] != "M_0003"]
    drop = 100*(1-second["mae"]/b["mae"])
    reduced = 100*(1-sum(r["V2"]["mae"] for r in rest)/sum(r["B"]["mae"] for r in rest))
    share = 100*gains["M_0003"]/sum(gains.values())
    check((first["worse_over_one"], second["worse_over_one"]) == (60, 5)
          and round(drop, 2) == 1.57 and round(reduced, 2) == .09 and round(share, 1) == 94.4,
          "Unexpected concentration or frame count; revise the report")
    return dict(HeldRows="\n".join(table), HeldDrop=f"{drop:.2f}"+r"\%",
                HeldShare=f"{share:.1f}"+r"\%", HeldOther=f"{reduced:.2f}"+r"\%")

def paired_macros(directory: Path):
    results = heldout_macros(directory)
    _, dev, dev_doc = paired(directory, "development")
    _, test, test_doc = paired(directory, "heldout")
    check(dev_doc["code_sha256"] == test_doc["code_sha256"], "Development and holdout code differ")
    probe = json.loads((directory / "door.json").read_text(encoding="utf-8"))
    donors = probe["donors"]
    check(probe["clip"] == "M_0017" and probe["frame"] == 60 and probe["window_xywh"] == [47, 20, 40, 100],
          "Changed post-hoc door probe")
    check(len({d["donor"] for d in donors}) == 5 and
          all(d["matched_lines"] >= 1 and d["V1_median_absolute_px"] == 3
              and d["V2_median_absolute_px"] == 0 for d in donors), "Door probe now has different offsets")
    deltas = {(c, r["frame"]): (r["V2_l1"] - r["B_l1"]) / (3*r["mask_pixels"])
              for c, rows in test.items() for r in rows if r["mask_pixels"]}
    labels = [("M_0008", 60, "Lamp"), ("M_0017", 60, "Door"),
              ("M_0003", 25, "LargestDrop"), ("M_0004", 74, "Shadow")]
    check(min(deltas, key=deltas.get) == labels[2][:2] and max(deltas, key=deltas.get) == labels[3][:2],
          "Held-out extremes changed")
    panels = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    check(len(panels) == 4, "Expected four rows in paired/comparison.png")
    for panel, (clip, frame, label) in zip(panels, labels):
        check((panel["clip"], panel["frame"]) == (clip, frame), "Diagnostic contact sheet changed")
        row = next(r for r in (dev if clip in dev else test)[clip] if r["frame"] == frame)
        scores = [row[k+"_l1"] / (3*row["mask_pixels"]) for k in METHODS]
        check(len(panel["mae_B_V1_V2"]) == 3 and
              all(math.isclose(a,b,abs_tol=1e-8) for a,b in zip(scores,panel["mae_B_V1_V2"])),
              "Diagnostic values and full-frame CSV do not agree")
        if label != "LargestDrop":
            results["Trial"+label] = r"\to ".join(f"{score:.2f}" for score in scores)
    return results
