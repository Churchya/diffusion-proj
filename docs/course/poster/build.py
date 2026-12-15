#!/usr/bin/env python3
"""Verify archived observations, typeset the editable Gemini poster and render a proof."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import shutil
import subprocess

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "demo/site/img"
CASES = {"lamp": ("M_0008", 60), "gain": ("M_0005", 30),
         "weak": ("M_0005", 68), "seat": ("M_0006", 68)}
COLUMNS = ["input", "B", "prior", "candidate", "reference"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def figures(check):
    """Extract untouched RGB cells or verify the checked-in files byte-for-pixel."""
    d = json.loads((SRC / "recovery.json").read_text(encoding="utf-8"))
    require(d["columns"] == COLUMNS, "unexpected gallery schema")
    out = HERE / "figures"
    if not check:
        out.mkdir(exist_ok=True)
    for name, case in CASES.items():
        window = d["gallery"][name]
        require((window["clip"], window["shown"]) == case, "case drift: " + name)
        sheet = Image.open(SRC / f"recovery-{name}.png").convert("RGB")
        digest = hashlib.sha256(sheet.tobytes()).hexdigest()
        require(digest == d["sheet_rgb_sha256"][name] and sheet.size == (640, 2048),
                "invalid atlas: " + name)
        y = 128 * (window["shown"] - window["first"])
        for k, column in enumerate(COLUMNS):
            cell = sheet.crop((128*k, y, 128*(k+1), y+128))
            dest = out / f"{name}-{column}.png"
            if check:
                got = Image.open(dest).convert("RGB")
                require(got.size == cell.size and got.tobytes() == cell.tobytes(),
                        "unexpected crop: " + dest.name)
            else:
                cell.save(dest)
    samples = [(int(key.rsplit("_", 1)[1]), row["mae"])
               for key, row in d["clips"].items() if not row["development"]]
    require(len(samples) == 9 and d["archive"]["scored"] == 661, "sample count")
    means = [sum(m[k] for _, m in samples)/len(samples) for k in COLUMNS[1:4]]
    require([round(a, 3) for a in means] == [9.703, 9.406, 8.489], "MAE drift")
    require(round(100*(1-means[2]/means[0]), 2) == 12.51, "relative MAE drift")
    lines = []
    for n, (case_id, m) in enumerate(samples, 1):
        delta = m["B"] - m["candidate"]
        lines.append("\\scene{%d}{%.4f}{%.3f}{%02d}\n" % (n, delta, delta, case_id))
    dst = out / "deltas.tex"
    if check:
        require(dst.read_text(encoding="utf-8") == "".join(lines), "plot drift")
    else:
        dst.write_text("".join(lines), encoding="utf-8")
    print("20 frame crops, 9 scene deltas, mean MAE and relative gain verified.")


def compile_poster():
    import fitz
    with TemporaryDirectory() as dirname:
        build = Path(dirname)
        for _ in range(2):
            cmd = ["xelatex", "-no-shell-escape", "-interaction=nonstopmode",
                   "-halt-on-error", "-output-directory=" + str(build), "poster.tex"]
            p = subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if p.returncode:
                raise RuntimeError(p.stdout[-3000:].decode("utf-8", errors="replace"))
        log = (build / "poster.log").read_text(encoding="utf-8", errors="replace")
        for issue in ("Missing character:", "Overfull \\vbox", "Overfull \\hbox"):
            require(issue not in log, issue)
        with fitz.open(build / "poster.pdf") as doc:
            require(len(doc) == 1, "poster must be one page")
            page = doc[0]
            dims = [round(v * 25.4 / 72) for v in (page.rect.width, page.rect.height)]
            require(dims == [841, 594], "paper size")
            for word in ("SATR-G", "12.51%", "Yuyang Liu", "Churchya", "PROVE"):
                require(word in page.get_text(), "missing string: " + word)
            require(len(page.get_image_info()) == 20, "incomplete grid")
            require(all(doc.extract_font(f[0])[3] for f in page.get_fonts()), "unembedded fonts")
            page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(build / "poster.png")
        for name in ("poster.pdf", "poster.png"):
            shutil.copyfile(build / name, HERE / name)
    print("One A1 landscape page, 20 images, embedded fonts, vector text.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify figures without writing or compiling")
    args = parser.parse_args()
    figures(args.check_only)
    if not args.check_only:
        compile_poster()
