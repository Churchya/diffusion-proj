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
GALLERY = HERE.parents[2] / "demo/site/img"
RESULTS = HERE.parent / "experiments/challengers/results"
METHODS = {
    "guard": "8966951a674156996deb2838eeaa4061680f53ce7c11e3c2c670c4af0f40eb3d",
    "illum": "464b0f264db5884b95d3dc5433d4e15bd646782ba763c3f5dfd60f59521266b5",
}
SHEETS = {
    "lamp": ("M_0008", 60, "fcb0954f9895b0c474855102a81cb613db333d6b3a7eb95949e97ae23a216458"),
    "seat": ("M_0006", 68, "474a450c8891fb7590c1a885d69bcd6b10eea5939ba6c073f99b913f2e370d45"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_exploration(html):
    """Two posterior diagnostics, not rows in the 80-video benchmark."""
    manifest = json.loads((GALLERY / "recovery.json").read_text(encoding="utf-8"))
    clips = manifest["clips"]
    roster = {name for name, row in clips.items() if not row["development"]}
    require(len(roster) == 9 and "M_0008" not in roster and "M_0017" not in roster,
            "Check replay/development split.")
    require(manifest["code_sha256"]["candidate"] == METHODS["guard"], "Unexpected gallery variant.")
    terms = []
    for name, method in METHODS.items():
        data = json.loads((RESULTS / f"{name}-archive/result.json").read_text(encoding="utf-8"))
        require(data["sha256"] == method, "Changed postprocessor.")
        rows = data["records"]
        require(len(rows) == 9 and {r["clip"] for r in rows} == roster, "Mismatched archive clips.")
        for row in rows:
            entry = clips[row["clip"]]
            require(entry["blob"] == row["blob"] and entry["yuv_sha256"] == row["yuv_sha256"]
                    and entry["mask_pixels"] == row["mask_pixels"] and row["frames"] == 76,
                    "Mismatched decode or mask.")
            if name == "guard":
                require(row["prediction_sha256"] == entry["candidate_sha256"], "Output hash mismatch.")
        base = sum(r["B"]["mae"] for r in rows) / len(rows)
        test = sum(r["X"]["mae"] for r in rows) / len(rows)
        gain = 1 - test / base
        scored = sum(r["scored"] for r in rows)
        worse = sum(r["X"]["worse_over_one"] for r in rows)
        require(scored == 661 and worse == (6 if name == "guard" else 1), "Review frame totals.")
        if name == "guard":
            terms.extend([f"{base:.3f}", f"{test:.3f}", f"−{gain:.2%}"])
        else:
            terms.append(f"{gain:.2%}")
        print(f"Verified {name}: estimated-mask RGB MAE {base:.3f} to {test:.3f}, "
              f"gain {gain:.2%}, rises over 1 on {worse}/{scored} frames.")
    require(all(t in re.sub(r"<[^>]+>", "", html) for t in terms), "Review aggregate values.")
    require("估计遮罩内 RGB 平均绝对误差" in html and "非重跑模型" in html
            and "661 帧的估计遮罩非空" in html and "6 帧误差增加超过 1" in html,
            "Review the denominator and caveat next to the results.")


def verify_controls(html):
    """Read only the separately scored controls, with their own known masks."""
    data = json.loads((RESULTS / "guard-controls.json").read_text(encoding="utf-8"))
    require(data["split"] == "confirmation" and data["passed_controls"] and all(data["checks"].values()),
            "Review the independent control decision.")
    summary = {r["method"]: r["results"]["all"]["mae"] for r in data["runs"]}
    ids = None
    for label in ("v2", "guard"):
        source = RESULTS / f"{label}-confirmation/result.json"
        run = json.loads(source.read_text(encoding="utf-8"))
        rows = run["records"]
        names = {r["clip"] for r in rows}
        require(len(rows) == len(names) == 24 and all(r["frames"] == 13 for r in rows),
                "Check the synthetic sequence count.")
        if label == "guard":
            require(ids == names and run["sha256"] == METHODS["guard"], "Mismatched confirmation run.")
        ids = names
        avg = sum(r["X"]["mae"] for r in rows) / len(rows)
        require(abs(summary[run["candidate"]] - avg) < 1e-9 and f"{avg:.2f}" in html,
                "Review synthetic control MAE.")
        print(f"Verified {label}: synthetic known-mask RGB MAE {avg:.2f} across 24 scenes.")


def gallery_terms(html):
    manifest = json.loads((GALLERY / "recovery.json").read_text(encoding="utf-8"))
    require(manifest["columns"] == ["input", "B", "prior", "candidate", "reference"],
            "Unexpected column order.")
    terms = []
    for name, (clip, frame, digest) in SHEETS.items():
        row = manifest["gallery"][name]
        require(row["clip"] == clip and row["shown"] == frame == row["first"] + 7,
                "Review frame selection.")
        require(f'{clip} · 帧 {frame}' in html and f'帧 {row["first"]}–{row["last"]}' in html,
                "Incorrect frame labels.")
        offsets = re.findall(r'viewBox="(\d+) 896 128 128"><use href="#' + name + r'"', html)
        require(offsets == ["0", "128", "384", "512"], "Review same-time SVG windows.")
        with Image.open(GALLERY / f"recovery-{name}.png") as im:
            require(im.size == (640, 2048) and im.mode == "RGB"
                    and sha256(im.tobytes()).hexdigest() == digest == manifest["sheet_rgb_sha256"][name],
                    "Changed RGB sprite.")
            patches = [im.crop((128*i, 0, 128*(i+1), 2048)) for i in range(5)]
            for column, key in enumerate(("B", "prior", "candidate"), 1):
                score = sum(ImageStat.Stat(ImageChops.difference(patches[column], patches[4])).mean)/3
                require(abs(score - row["methods"][key]["whole_crop_mae"]) < 1e-9,
                        f"Metric does not match pixels: {name}/{key}")
                if key != "prior" or name == "lamp":
                    terms.append(f"{score:.2f}")
    return terms


def verify_source():
    html = SOURCE.read_text(encoding="utf-8")
    require("<script" not in html.lower() and "url(" not in html.lower(), "Expected a static page.")
    refs = re.findall(r'href="([^"]+)"', html)
    expected = {f"../../../demo/site/img/recovery-{name}.png" for name in SHEETS}
    require({x for x in refs if not x.startswith("#")} == expected, "Unexpected image references.")
    local = gallery_terms(html)
    still = json.loads((EXAMPLES / "corne_comparison4.json").read_text())["mask_conditions"]["object"]
    video = json.loads((EXAMPLES / "prove_m_summary.json").read_text())
    keys = ("vanilla", "pixel_flow", "ours")
    require(still["images_per_method"] == 218, "CORNE-Val count has changed.")
    require(all(video[k][m]["count"] == 80 for k in keys for m in ("warp_err_edit", "tlpips")),
            "PROVE-M counts have changed.")
    warp = [video[k]["warp_err_edit"]["mean"] for k in keys]
    gain = still["psnr_full"]["osor_alpha"] - still["psnr_full"]["osor"]
    terms = local + [f"{gain:+.2f}", f"−{1 - warp[2]/warp[0]:.1%}"]
    for key, digits in (("psnr_full", 2), ("psnr_object", 2), ("outside_mae", 5)):
        terms.extend(f"{still[key][model]:.{digits}f}" for model in ("osor", "osor_alpha"))
    terms += [f"{x:.5f}" for x in warp] + [f"{video[k]['tlpips']['mean']:.5f}" for k in keys[1:]]
    require(all(x in re.sub(r"<[^>]+>", "", html) for x in terms), "Poster numbers no longer match the archive.")
    bars = list(map(float, re.findall(r'<rect x="236" y="\d+" width="([\d.]+)"', html)))
    require(len(bars) == 3 and all(abs(x * 490 / .020 - y) < .02 for x, y in zip(warp, bars)),
            "Recheck the zero-based alignment-error bars.")
    print("Verified archive figures:", ", ".join(terms).replace("−", "-"))
    verify_exploration(html)
    verify_controls(html)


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
        require(len(re.findall(r"image\s+640\s+2048\s", imgs)) >= 2,
                "Missing archive image sheet.")
        subprocess.run(["pdftoppm", "-scale-to", "2400", "-singlefile", "-png", pdf, png.with_suffix("")],
                       check=True)
    else:
        with pymupdf.open(pdf) as doc:
            require(len(doc) == 1, "The poster must be one page.")
            page = doc[0]
            w, h = page.rect.width, page.rect.height
            text = page.get_text()
            require(len({x[0] for x in page.get_images() if x[2:4] == (640, 2048)}) >= 2,
                    "Missing archive image sheet.")
            scale = 2400 / w
            page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).save(png)
    require(abs(w*25.4/72 - WIDTH_MM) < .6 and abs(h*25.4/72 - HEIGHT_MM) < .6, "Expected A1 landscape.")
    compact = "".join(text.split())
    for label in ["OutoftheMask", "一步扩散擦除中的背景保真与跨帧一致性", "车灯", "扶手", "SATR-G", "SATR-W",
                  "0.01172", "0.03034", "0.03922", "4.95", "41.1", "结论", "PROVE", "取舍", "12.51%", "9.73%", "估计遮罩内",
                  "独立合成对照", "7.56", "3.40", "已知遮罩内", "非实拍验证"]:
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
                   "--host-resolver-rules=MAP * ~NOTFOUND",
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
