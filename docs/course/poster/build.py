#!/usr/bin/env python3
"""Check the paired PROVE-M scores, generate vector figure data, and typeset the A1 poster."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from statistics import fmean
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1] / "evaluation"
FIG = HERE / "figures"
MODES = ("upstream", "internal", "coherent")
METRICS = ("masked_mae", "warp_err_edit", "psnr_full", "sec_per_frame")
SUBSETS = {"All": "full80", "Subset": "except_14_and_probe2"}
SKIP = set(range(1, 9)) | {12, 13, 17, 22, 38, 40, 49, 67}
LABELS = (r"逐帧 OSOR", r"时序版", r"\key{Coherent}")
# Scene: (clip, frame number, left, top, width, height), in pixels from the top-left of pre-encode RGB.
CASES = {"Ship": (43, 60, 164, 0, 604, 424),
         "Stand": (61, 20, 324, 150, 284, 284),
         "Toy": (53, 40, 319, 134, 224, 224)}
COLUMNS = ("input", *MODES, "gt", "mask")


def require(value, message):
    if not value:
        raise ValueError(message)


def data():
    summary = json.loads((EVAL / "summary.json").read_text(encoding="utf-8"))
    with (EVAL / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    rows = {(r["clip"], r["mode"]): r for r in raw}
    require(len(rows) == len(raw) == 240 and summary["complete"], "expected 80 x 3 complete records")
    subset_ids, means = {}, {}
    for name, group in SUBSETS.items():
        ids = [f"M_{i:04}" for i in range(1, 81) if name == "All" or i not in SKIP]
        subset_ids[name] = ids
        record = summary["groups"][group]
        require(ids == sorted(record["ids"]) and record["complete"], group)
        for mode in MODES:
            values = {}
            for metric in METRICS:
                value = fmean(float(rows[cid, mode][metric]) for cid in ids)
                require(math.isclose(value, record["methods"][mode][metric]["mean"], abs_tol=1e-11),
                        f"{group} {mode}: {metric} disagrees with summary.json")
                values[metric] = value
            means[name, mode] = values
        for mode in MODES[:-1]:
            for metric in METRICS[:2]:
                deltas = [float(rows[cid, mode][metric]) - float(rows[cid, 'coherent'][metric]) for cid in ids]
                count = [sum(d > 0 for d in deltas), deltas.count(0), sum(d < 0 for d in deltas)]
                ref = record["coherent_vs"][mode][metric]
                require(count == [ref["wins"], ref["ties"], ref["losses"]], "paired counts")
                pct = 100 * (1 - means[name, 'coherent'][metric] / means[name, mode][metric])
                require(math.isclose(pct, ref["reduction_pct"], abs_tol=1e-9), "percentage")
    require(sum(rows[c, "internal"]["rgb_sha256"] == rows[c, "coherent"]["rgb_sha256"]
                for c in subset_ids["All"]) == 44, "unexpected number of unchanged clips")
    return rows, means, subset_ids, summary


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(source, rows):
    """Optional import: retain unmodified PNGs. Cropping happens *only* in LaTeX."""
    FIG.mkdir(exist_ok=True)
    records = {}
    for scene, (i, frame, *_) in CASES.items():
        cid = f"M_{i:04}"
        base = source / cid
        proof = json.loads((base / "verified.json").read_text(encoding="utf-8"))
        hashes = {mode: rows[cid, mode]["rgb_sha256"] for mode in MODES}
        require(proof["clip"] == cid and proof["full_81_rgb_sha256"] == hashes, cid + ": RGB hash mismatch")
        target = next(r for r in proof["per_frame"] if r["frame"] == frame)
        files = {}
        for item in [f"f{frame:02}-{name}" for name in COLUMNS] + (["f00-input"] if scene == "Ship" else []):
            path = base / (item + ".png")
            name = f"{cid}-{item}.png"
            shutil.copyfile(path, FIG / name)
            files[name] = digest(path)
        records[scene] = dict(clip=cid, frame=frame, size=list(proof["shape"][1:3][::-1]), rgb_sha256=hashes,
                            frame_masked_mae=target, png_sha256=files)
    (FIG / "frames.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_frame(cid, number, frame):
    from PIL import Image, ImageChops, ImageStat

    def path(key):
        return FIG / f"{cid}-f{number:02}-{key}.png"

    target = frame["frame_masked_mae"]
    mask = Image.open(path("mask")).convert("L")
    gt = Image.open(path("gt")).convert("RGB")
    require(target["frame"] == number and mask.size == gt.size == tuple(frame["size"]), cid + ": geometry")
    require(ImageStat.Stat(mask).sum[0] == 255 * target["mask_pixels"], cid + ": mask")
    for mode in ("input", *MODES):
        img = Image.open(path(mode))
        require(img.mode == "RGB" and img.size == mask.size, cid + ": invalid " + mode)
        if mode in MODES:
            mae = fmean(ImageStat.Stat(ImageChops.difference(img, gt), mask=mask).mean)
            require(math.isclose(mae, target[mode], abs_tol=1e-8), cid + ": frame MAE mismatch")


def figures(rows, means, groups, summary, check):
    frames = json.loads((FIG / "frames.json").read_text(encoding="utf-8"))
    tex, points = [], []

    def define(name, text):
        tex.append(r"\newcommand{\%s}{%s}" % (name, text))

    for label, group in SUBSETS.items():
        stats = summary["groups"][group]["coherent_vs"]
        lines = []
        for mode, name in zip(MODES, LABELS):
            vals = means[label, mode]
            cells = [f"{vals[key]:.{n}f}" for key, n in zip(METRICS, (4, 6, 2))]
            if mode == "coherent":
                cells = [r"\key{%s}" % c for c in cells]
            count = str(len(groups[label])) if mode == "upstream" else ""
            lines.append(" & ".join([count, name] + cells) + r" \\")
        define(label + "Rows", "\n" + "\n".join(lines) + "%\n")
        for metric, word in zip(METRICS[:2], ("MAE", "Warp")):
            ref = stats["upstream"][metric]
            define(label + word, "%.1f" % ref["reduction_pct"] + r"\%")
            define(label + word + "Wins", str(ref["wins"]))
            define(label + word + "Losses", str(ref["losses"]))
    ref = summary["groups"]["full80"]["coherent_vs"]["internal"]["masked_mae"]
    for tag in ("wins", "ties", "losses"):
        define("Refine" + tag.capitalize(), str(ref[tag]))
    define("RefineMAE", "%.1f" % ref["reduction_pct"] + r"\%")
    define("TimeBase", "%.2f" % means["All", "upstream"]["sec_per_frame"])
    define("TimeFinal", "%.2f" % means["All", "coherent"]["sec_per_frame"])
    for cid in groups["All"]:
        x, y = [100 * (1 - float(rows[cid, "coherent"][k]) / float(rows[cid, "upstream"][k]))
                for k in METRICS[:2]]
        require(-80 < x < 80 and 0 < y < 80, cid + ": adjust graph limits")
        points.append(r"\datum{%.5f}{%.5f}{%s}{%s}" % (x, y, "jade" if x > 0 else "muted", cid[-2:]))
    for name, (i, number, x, y, width, height) in CASES.items():
        cid = f"M_{i:04}"
        frame = frames[name]
        w, h = frame["size"]
        require(0 <= x <= w-width and 0 <= y <= h-height and number == frame["frame"], cid + ": crop")
        expected = {f"{cid}-f{number:02}-{col}.png" for col in COLUMNS}
        if name == "Ship":
            expected.add("M_0043-f00-input.png")
        require(set(frame["png_sha256"]) == expected, cid + ": panel set")
        for path, sha in frame["png_sha256"].items():
            require(digest(FIG / path) == sha, path + ": changed PNG")
        for mode in MODES:
            require(rows[cid, mode]["rgb_sha256"] == frame["rgb_sha256"][mode], cid + ": changed run")
        verify_frame(cid, number, frame)
        define(name + "Panel", r"\panel{%s-f%02d}{%d %d %d %d}" % (cid, number, x, h-y-height, x+width, h-y))
        vals = [f"{frame['frame_masked_mae'][m]:.2f}" for m in MODES]
        define(name + "Scores", r"\scores{%s}{%s}{%s}" % tuple(vals))
    for path, lines in [("metrics.tex", tex), ("points.tex", points)]:
        dest = FIG / path
        txt = "\n".join(lines) + "\n"
        if check:
            require(dest.read_text(encoding="utf-8") == txt, path + ": mismatch, regenerate with build.py")
        else:
            dest.write_text(txt, encoding="utf-8")
    print("Verified 240 scores, 80/64 subsets, 80 plot points and 16 frame PNGs, 3 binary masks and 9 frame MAEs.")


def run(*command):
    p = subprocess.run(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", errors="replace")
    if p.returncode:
        raise RuntimeError(text[-2500:])
    return text


def compile_poster():
    with TemporaryDirectory() as dirname:
        build = Path(dirname)
        for _ in range(2):
            run("xelatex", "-no-shell-escape", "-interaction=nonstopmode",
                "-halt-on-error", "-output-directory=" + str(build), "poster.tex")
        log = (build / "poster.log").read_text(encoding="utf-8", errors="replace")
        for issue in ("Missing character:", "Overfull \\vbox", "Overfull \\hbox"):
            require(issue not in log, issue)
        pdf = str(build / "poster.pdf")
        info = run("pdfinfo", pdf)
        require(re.search(r"Pages:\s+1\b", info), "expected one page")
        size = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
        require(size and [round(float(x) * 25.4 / 72) for x in size.groups()] == [841, 594], "expected A1 landscape")
        fonts = run("pdffonts", pdf).splitlines()[2:]
        require(fonts and all(re.search(r"\byes\s+(?:no|yes)\s+(?:no|yes)\s+\d+\s+\d+\s*$", s) for s in fonts),
                "unembedded font")
        text = re.sub(r"\s+", "", run("pdftotext", "-enc", "UTF-8", "-layout", pdf, "-"))
        for word in ("YuyangLiu·LinghanChen", "CoherentVideo-OSOR", "13.1%", "48.1%", "10.9%", "46.3%",
                     "17.3825", "15.1081", "0.010330", "15.9923", "0.010804"):
            require(word in text, "missing PDF text: " + word)
        run("pdftoppm", "-singlefile", "-scale-to", "3200", "-png", pdf, str(build / "poster"))
        for name in ("poster.pdf", "poster.png"):
            shutil.copyfile(build / name, HERE / name)
        print(f"A1 landscape, 1 page, {len(fonts)} embedded fonts, no overfull boxes or missing glyphs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Verify local evidence and tables; write nothing")
    mode.add_argument("--prepare-only", action="store_true", help="Update figure data without running TeX")
    mode.add_argument("--import-frames", type=Path, help="Import verified full-size PNG extractions; do not run TeX")
    args = parser.parse_args()
    records = data()
    if args.import_frames:
        stage(args.import_frames, records[0])
    figures(*records, args.check_only)
    if not (args.check_only or args.prepare_only or args.import_frames):
        compile_poster()
