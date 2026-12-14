#!/usr/bin/env python3
"""Verify the two paired examples and archive statistics, then typeset the A1 poster.

Run in the checkout: python docs/course/poster/build.py
Needs Python >= 3.10, Pillow, Chromium/Chrome/Edge, and either PyMuPDF or Poppler.
This is an archive reader, not an inference or evaluation entry point.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageStat

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "poster.html"
EXAMPLES = HERE.parents[2] / "examples"
WIDTH_MM, HEIGHT_MM = 841, 594
SHEETS = {
    "0017": "b87a85fdcb6ce26ba264ed052c8d65889c0b4c261a16b8b63882a43e9c0e0185",
    "0038": "1a7444e74309089f6625c7b698230be6b5c27e1f30712bd803ff7667efd4de45",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_exploration(html):
    # This separate postprocessor is not one of the 80-video benchmark rows.
    heldout = HERE.parent / "experiments" / "paired" / "heldout.json"
    require(heldout.is_file(), "Missing experiments/paired/heldout.json: cannot verify poster.")
    data = json.loads(heldout.read_text(encoding="utf-8"))
    rows = data["records"]
    require(len(rows) == len({r["clip"] for r in rows}) == 9, "Review the held-out clip count.")
    portrait = {"M_0005", "M_0013", "M_0038"}
    require(all(r["panel_hw_after_trim"] == ([423, 256] if r["clip"] in portrait else [223, 456])
                for r in rows), "Check MP4 orientation and post-trim geometry.")
    baseline = sum(r["B"]["mae"] for r in rows)
    candidate = sum(r["V2"]["mae"] for r in rows)
    relative = 1 - candidate / baseline  # ratio of clip means, not mean of the ratios
    n_improved = sum(r["V2"]["mae"] <= .99 * r["B"]["mae"] for r in rows)
    require(f"{relative:.2%}" in html and f"{relative:.2%}" == "3.06%" and relative < .05,
            "Review the separate mean-MAE change and decision.")
    require(n_improved == 4 and not data["evaluation"]["passed"], "Review the activation gate.")
    print(f"Verified independent exploration: MAE {baseline/9:.3f} to {candidate/9:.3f}, "
          f"down {relative:.2%}; {n_improved}/9 clips at least 1% better, not enabled.")


def verify_source():
    html = SOURCE.read_text(encoding="utf-8")
    require("<script" not in html.lower() and "url(" not in html.lower(), "Expected a static page.")
    refs = re.findall(r'href="([^"]+)"', html)
    expected = {f"../../../examples/prove_m/M_{n}_advantage_preview.png" for n in SHEETS}
    require({x for x in refs if not x.startswith("#")} == expected, "Unexpected image references.")
    for n, signature in SHEETS.items():
        file = EXAMPLES / "prove_m" / f"M_{n}_advantage_preview.png"
        require(sha256(file.read_bytes()).hexdigest() == signature, f"Review changed crop bounds in {file.name}")
    with Image.open(EXAMPLES / "prove_m" / "M_0017_advantage_preview.png") as preview:
        img = preview.convert("RGB")
        patches = [img.crop((456 * i + 393, 145, 456 * i + 450, 179)) for i in range(1, 5)]
        errors = [sum(ImageStat.Stat(ImageChops.difference(p, patches[3])).mean) / 3 for p in patches[:3]]
    still = json.loads((EXAMPLES / "corne_comparison4.json").read_text())["mask_conditions"]["object"]
    video = json.loads((EXAMPLES / "prove_m_summary.json").read_text())
    keys = ("vanilla", "pixel_flow", "ours")
    require(still["images_per_method"] == 218, "CORNE-Val count has changed.")
    require(all(video[k][m]["count"] == 80 for k in keys for m in ("warp_err_edit", "tlpips")),
            "PROVE-M counts have changed.")
    warp = [video[k]["warp_err_edit"]["mean"] for k in keys]
    gain = still["psnr_full"]["osor_alpha"] - still["psnr_full"]["osor"]
    terms = [f"{x:.2f}" for x in errors] + [f"{gain:+.2f}", f"−{1 - warp[2]/warp[0]:.1%}"]
    for key, digits in (("psnr_full", 2), ("psnr_object", 2), ("outside_mae", 5)):
        terms.extend(f"{still[key][model]:.{digits}f}" for model in ("osor", "osor_alpha"))
    terms += [f"{x:.5f}" for x in warp] + [f"{video[k]['tlpips']['mean']:.5f}" for k in keys[1:]]
    require(all(x in re.sub(r"<[^>]+>", "", html) for x in terms), "Poster numbers no longer match the archive.")
    bars = list(map(float, re.findall(r'<rect x="236" y="\d+" width="([\d.]+)"', html)))
    require(len(bars) == 3 and all(abs(x * 490 / .020 - y) < .02 for x, y in zip(warp, bars)),
            "Recheck the zero-based alignment-error bars.")
    print("Verified archive figures:", ", ".join(terms).replace("−", "-"))
    verify_exploration(html)


def browser_path(browser):
    if browser:
        return browser
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge", "chrome"):
        if path := shutil.which(name):
            return path
    for folder in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        for app in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
            path = Path(os.environ.get(folder, "")) / app
            if path.is_file():
                return str(path)
    raise RuntimeError("Supply --browser PATH to your Chrome/Chromium/Edge binary.")


def validate_and_preview(pdf, png):
    try:
        import pymupdf
    except ImportError:
        info = subprocess.check_output(["pdfinfo", pdf], env={**os.environ, "LC_ALL": "C"}).decode()
        require(re.search(r"Pages:\s+1\s", info), "The poster must be one page.")
        size = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
        require(size, "Could not read PDF dimensions.")
        w, h = map(float, size.groups())
        text = subprocess.check_output(["pdftotext", "-raw", pdf, "-"]).decode("utf-8")
        imgs = subprocess.check_output(["pdfimages", "-list", pdf]).decode()
        require(all(re.search(fr"{a}\s+{b}\s+", imgs) for a, b in [(2280, 512), (1280, 912)]),
                "Missing archive image sheet.")
        subprocess.run(["pdftoppm", "-scale-to", "2400", "-singlefile", "-png", pdf, png.with_suffix("")],
                       check=True)
    else:
        with pymupdf.open(pdf) as doc:
            require(len(doc) == 1, "The poster must be one page.")
            page = doc[0]
            w, h = page.rect.width, page.rect.height
            text = page.get_text()
            require({(2280, 512), (1280, 912)} <= {x[2:4] for x in page.get_images()}, "Missing archive image sheet.")
            scale = 2400 / w
            page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).save(png)
    require(abs(w*25.4/72 - WIDTH_MM) < .6 and abs(h*25.4/72 - HEIGHT_MM) < .6, "Expected A1 landscape.")
    compact = "".join(text.split())
    for label in ["OutoftheMask", "一步扩散擦除中的背景保真与跨帧一致性", "出口标志", "灭火器",
                  "0.01172", "0.03034", "0.03922", "4.95", "41.1", "结论", "PROVE", "探索", "3.06%", "未达预设门槛"]:
        require(label in compact, f"Missing PDF text: {label}")
    print(f"One searchable A1 page: {w*25.4/72:.2f} × {h*25.4/72:.2f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="Path to a Chrome-compatible browser.")
    parser.add_argument("--check-only", action="store_true", help="Only check the underlying data.")
    parser.add_argument("--no-sandbox", action="store_true", help="Only for local, trusted HTML in a root container.")
    args = parser.parse_args()
    verify_source()
    if args.check_only:
        return
    with TemporaryDirectory(prefix="ootm-print-", ignore_cleanup_errors=True) as work:
        pdf, png = Path(work) / "poster.pdf", Path(work) / "poster.png"
        command = [browser_path(args.browser), "--headless", "--disable-gpu", "--disable-background-networking",
                   "--disable-extensions", "--disable-sync", "--disable-component-update",
                   "--no-first-run", "--no-default-browser-check", "--no-pdf-header-footer",
                   f"--user-data-dir={work}/profile", f"--print-to-pdf={pdf}"]
        if args.no_sandbox:
            command.append("--no-sandbox")
        subprocess.run(command + [SOURCE.as_uri()], check=True, timeout=90,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        validate_and_preview(pdf, png)
        for f in (pdf, png):
            shutil.copyfile(f, HERE / f.name)


if __name__ == "__main__":
    main()
