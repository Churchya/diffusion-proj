"""Reproduce the tables and paired diagnostics from the pinned archives, without any GPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT / "docs" / "evaluation"
MODES = ("upstream", "internal", "coherent")
LABELS = ("原版 OSOR", "时序版", "Coherent Video-OSOR")
ALL = [f"M_{i:04d}" for i in range(1, 81)]
EXPOSED = [f"M_{i:04d}" for i in [*range(1, 9), 12, 13, 17, 22, 38, 40, 49, 67]]
SUBSET = [k for k in ALL if k not in EXPOSED]
MAE, WARP = "masked_mae", "warp_err_edit"


def require(cond, what):
    if not cond:
        raise ValueError(what)


def pinned(path, digest):
    text = path.read_text(encoding="utf-8")
    require(hashlib.sha256(text.encode()).hexdigest() == digest, f"Review revised evidence: {path}")
    return text


def check_near(actual, target, label):
    require(math.isclose(actual, target, abs_tol=1e-12, rel_tol=1e-12), f"{label}: {actual} != {target}")


def texrow(*xs):
    return " & ".join(xs) + r" \\"


def read_legacy():
    raw = pinned(ROOT/"assets/corne.tsv", "bc39496a7c4475a03f90f9dedd97e26774606ba456d5cfc019df322b3b8b085d")
    fields = defaultdict(set)
    for row in csv.reader(io.StringIO(raw), delimiter="\t"):
        p = Path(row[1])
        if p.parent.name in {"bg", "shot", "mask_sam", "mask_eff"}:
            fields[p.parent.name].add(p.stem)
    require(len(fields) == 4 and len(set.intersection(*fields.values())) == 218, "CORNE intersection")
    require(set.union(*fields.values()) - fields["shot"] == {"000111"}, "CORNE missing shot")
    raw = pinned(ROOT/"examples/corne_comparison4.json",
                 "2c9e3daddd915263461a571e54feb931916b64f8b9544a4bcf59df1f2ba0b46b")
    c = json.loads(raw)["mask_conditions"]["object"]
    require(c["images_per_method"] == 218, "CORNE sample count")
    return "\n".join(texrow(label, *(f"{c[f][m]:.2f}" for f in
        ("psnr_full", "psnr_object", "psnr_effect_only")), f"{c['outside_mae'][m]:.5f}")
        for label, m in [("原版 OSOR", "osor"), ("OSOR + Alpha", "osor_alpha")])


def evidence():
    tab = pinned(EVAL/"scores.csv", "866a7107e30cd9c05ada19ae7a533a74e165bf2f30fd19351b827f7ed7710288")
    summary = json.loads(pinned(EVAL/"summary.json",
        "7ca8685c5f6b40fdac4c07496ccfc5df6874695acaf347940928f4d6b606bf1e"))
    require(summary["complete"] and summary["count"] == 80 and not summary["pending"], "Partial protocol")
    require(summary["protocol_id"] == "0894594769a635a2b7a159f76bde2a1079466232aaf52ffd3df429c74c87a085", "Protocol")
    data = {}
    for line in csv.DictReader(io.StringIO(tab)):
        key = line.pop("clip"), line.pop("mode")
        require(key not in data, f"Duplicate {key}")
        digest = line.pop("rgb_sha256")
        require(len(bytes.fromhex(digest)) == 32, f"Missing hash: {key}")
        values = {k: float(v) for k, v in line.items()}
        require(all(math.isfinite(v) for v in values.values()), f"Non-finite: {key}")
        data[key] = dict(values, rgb_sha256=digest)
    require(set(data) == {(c, m) for c in ALL for m in MODES}, "Missing or unknown run")
    for c in ALL:
        i, f = data[c, "internal"], data[c, "coherent"]
        for metric in ("unmasked_mae", "halo_mae", "background_mae", "background_preservation_mae", "outside_mae"):
            require(i[metric] == f[metric], f"{c}: non-target metric changed: {metric}")
        require((i["rgb_sha256"] == f["rgb_sha256"]) == (i[MAE] == f[MAE]), f"{c}: tie/hash mismatch")
    return data, summary["groups"]


def generate(bootstrap):
    if bootstrap:
        import numpy as np
    data, groups = evidence()
    macros = {"ImageRows": read_legacy()}
    table, pairs = [], []

    def seq(ids, m, metric=MAE):
        return [data[c, m][metric] for c in ids]

    def diff(ids, base, metric=MAE):
        return [data[c, "coherent"][metric] - data[c, base][metric] for c in ids]

    for ids, name, label in [(ALL, "full80", "全量"), (SUBSET, "except_14_and_probe2", "子集")]:
        n, g = len(ids), groups[name]
        require(g["ids"] == ids and g["complete"] and g["count"] == g["planned"] == n, name)
        if table:
            table.append(r"\midrule")
            pairs.append(r"\midrule")
        for mode, printed in zip(MODES, LABELS):
            for k, s in g["methods"][mode].items():
                values = seq(ids, mode, k)
                require(s["count"] == n, f"{mode}/{k}")
                check_near(fmean(values), s["mean"], k)
                check_near(median(values), s["median"], k)
            table.append(texrow(f"{label} {n}" if mode == "upstream" else "", printed,
                *(f"{fmean(seq(ids, mode, k)):.{prec}f}" for k, prec in
                   [(MAE, 4), (WARP, 6), ("psnr_full", 2), ("lpips_full", 4), ("sec_per_frame", 3)])))
        for ref, short in [("upstream", "原版"), ("internal", "时序版")]:
            for k in (MAE, WARP):
                stats = g["coherent_vs"][ref][k]
                ds = diff(ids, ref, k)
                check_near(fmean(ds), stats["mean_delta"], k)
                check_near(median(ds), stats["median_delta"], k)
                check_near(-100 * fmean(ds) / fmean(seq(ids, ref, k)), stats["reduction_pct"], k)
                wtl = (sum(d < 0 for d in ds), ds.count(0), sum(d > 0 for d in ds))
                require(wtl == tuple(stats[x] for x in ("wins", "ties", "losses")), name + k)
                if bootstrap:
                    samples = np.random.default_rng(42).choice(ds, size=(2000, n), replace=True).mean(axis=1)
                    for a, b in zip(np.percentile(samples, [2.5, 97.5]), stats["paired_clip_bootstrap_ci95_delta"]):
                        check_near(float(a), b, "bootstrap/" + name + k)
            stats = g["coherent_vs"][ref][MAE]
            wtl = "/".join(str(stats[x]) for x in ("wins", "ties", "losses"))
            lo, hi = stats["paired_clip_bootstrap_ci95_delta"]
            pairs.append(texrow(str(n), short, wtl, f"${stats['mean_delta']:.3f}$",
                f"$[{lo:.3f}, {hi:.3f}]$", f"{stats['reduction_pct']:.1f}" + r"\%"))
    macros["VideoRows"] = "\n".join(table)
    macros["PairedRows"] = "\n".join(pairs)
    for base, key in [("upstream", "AgainstOriginal"), ("internal", "AgainstTemporal")]:
        gains = sorted((-x for x in diff(ALL, base)), reverse=True)
        macros[key] = ",".join(f"{i}/{x:.5f}" for i, x in enumerate(gains, 1))
    for metric, key in [(MAE, "AtlasShare"), (WARP, "WarpShare")]:
        ratio = fmean(diff(ALL, "internal", metric)) / fmean(diff(ALL, "upstream", metric))
        macros[key] = f"{100 * (ratio if metric == MAE else 1-ratio):.1f}" + r"\%"
    require(sum(d > 0 and t == 0 for d, t in zip(diff(ALL, "upstream"), diff(ALL, "internal"))) == 14,
            "Failures even without transfer")
    require([k for k in EXPOSED if diff([k], "upstream")[0] > 0] == ["M_0004"], "Exposed failures")
    require(min(SUBSET, key=lambda k: diff([k], "upstream")[0]) == "M_0043"
            and max(ALL, key=lambda k: diff([k], "upstream")[0]) == "M_0058"
            and max(ALL, key=lambda k: diff([k], "internal")[0]) == "M_0076", "Case selection")
    reduced = [c for c in SUBSET if c != "M_0043"]
    for m, key in [("upstream", "TrimOriginal"), ("internal", "TrimTemporal")]:
        macros[key] = f"{-100 * fmean(diff(reduced, m)) / fmean(seq(reduced, m)):.1f}" + r"\%"
    cases = json.loads((HERE/"figures/manifest.json").read_text(encoding="utf-8"))
    require([(x["clip"], x["t"]) for x in cases] == [("M_0043",60), ("M_0058",40), ("M_0076",40)], "Cases")
    for case in cases:
        cid = case["clip"]
        for m in MODES:
            require(case["rgb_sha256"][m] == data[cid,m]["rgb_sha256"], f"Unmatched run {cid}/{m}")
        require(len(case["crops"]) == 5, cid)
        for file, digest in case["crops"].items():
            require(hashlib.sha256((HERE/"figures"/file).read_bytes()).hexdigest() == digest, file)
        key = {"M_0043": "Boat", "M_0058":"Floor", "M_0076":"Shadow"}[cid]
        macros[key+"Errors"] = "、".join(f"{data[cid,m][MAE]:.3f}" for m in MODES)
    return "% Generated by verify.py from pinned reports and paired scores.\n" + "".join(
        "\\newcommand{\\" + k + "}{" + value + "}\n" for k, value in macros.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the TeX table inputs")
    parser.add_argument("--bootstrap", action="store_true", help="Also recompute paired confidence intervals (NumPy)")
    args = parser.parse_args()
    raw = generate(args.bootstrap)
    target = HERE / "numbers.tex"
    if args.write:
        target.write_text(raw, encoding="utf-8", newline="\n")
    require(target.read_text(encoding="utf-8") == raw, "Outdated tables; review evidence before running --write")
    print("Verified: 218 CORNE pairs; 240 runs; 80/64 means, medians and paired deltas; 15 case crops."
          + (" Recomputed paired 2,000-replicate bootstrap intervals." if args.bootstrap else ""))
