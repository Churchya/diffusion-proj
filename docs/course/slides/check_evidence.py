"""Audit the slide evidence offline. Optional --export checks PDF/PPTX pixel and note parity."""
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
scores = here.parents[1] / "evaluation"
frames = here / "frames"
slides = "".join((here / name).read_text("utf8") for name in ("main.tex", "closing.tex"))
notes = (here / "speaker-notes.md").read_text("utf8")
assert r"\usetheme{fdu}" in slides
assert "刘宇阳、谌令涵" in slides and "刘宇阳、谌令涵" in notes

# Original git objects at sonnyhcl/beamerthemefdu@b71b0c9. Allow Git's Windows line endings.
for name, expected in {
    "beamerthemefdu.sty": "9f6115ae955c02b47d26df5bff00a2a9c687bbb1",
    "resources/fudan.pdf": "9996111bfd35418990e58bbc7ce8a099bd28a390",
    "resources/background.pdf": "a1db2e1929795e93fc42d146d7ced9c974904f38",
    "LICENSE-fdu.txt": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
}.items():
    data = (here / name).read_bytes()
    if not name.endswith(".pdf"):
        data = data.replace(b"\r\n", b"\n")
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == expected, name


def read(path):
    return json.loads(path.read_text("utf8"))


image = read(here.parents[2] / "examples/corne_comparison4.json")["mask_conditions"]["object"]
assert image["images_per_method"] == 218
for key in ("psnr_full", "psnr_object"):
    gain = image[key]["osor_alpha"] - image[key]["osor"]
    assert f"{gain:.2f} dB" in slides

with (scores / "scores.csv").open(encoding="utf8", newline="") as source:
    raw = list(csv.DictReader(source))
rows = {(r["clip"], r["mode"]): r for r in raw}
groups = read(scores / "summary.json")["groups"]
full = {f"M_{i:04}" for i in range(1, 81)}
excluded = {*range(1, 9), 12, 13, 17, 22, 38, 40, 49, 67}
fixed = full - {f"M_{i:04}" for i in excluded}
assert len(raw) == len(rows) == 240 and len(fixed) == 64


def paired(group, ids, reference, key, scale):
    assert ids == set(groups[group]["ids"])
    stats = groups[group]["coherent_vs"][reference][key]
    a = [float(rows[c, reference][key]) for c in sorted(ids)]
    b = [float(rows[c, "coherent"][key]) for c in sorted(ids)]
    x, y = statistics.mean(a), statistics.mean(b)
    wins = sum(i > j for i, j in zip(a, b))
    ties = sum(i == j for i, j in zip(a, b))
    reduction = 100 * (1 - y / x)
    for field, value in (("reference_mean", x), ("coherent_mean", y), ("reduction_pct", reduction),
                         ("wins", wins), ("ties", ties), ("losses", len(ids) - wins - ties)):
        assert math.isclose(stats[field], value, abs_tol=1e-12), (group, key, field)
    if reference == "upstream":
        line = (f"{scale*x:.3f} & {scale*y:.3f} & "
                rf"\structure{{{reduction:.1f}\%}} & {wins}/{len(ids)}")
        assert line in slides, line
    else:
        assert f"{scale*x:.3f}" in slides and rf"{reduction:.1f}\%" in slides
        if key == "masked_mae":
            assert (wins, ties, len(ids) - wins - ties) == (32, 44, 4)


for metric, factor in (("masked_mae", 1), ("warp_err_edit", 1000)):
    paired("full80", full, "upstream", metric, factor)
    paired("except_14_and_probe2", fixed, "upstream", metric, factor)
    paired("full80", full, "internal", metric, factor)
unchanged = {c for c in full if rows[c, "internal"]["rgb_sha256"] == rows[c, "coherent"]["rgb_sha256"]}
assert len(unchanged) == 44 and "M_0058" in unchanged and "M_0076" not in unchanged

manifest = read(frames / "manifest.json")
assert set(manifest) == {"M_0043", "M_0058", "M_0076"} <= fixed
for clip, audit in manifest.items():
    for mode, sha in audit["full_81_rgb_sha256"].items():
        assert rows[clip, mode]["rgb_sha256"] == sha
    for suffix, sha in audit["png_sha256"].items():
        png = frames / (clip + "-" + suffix)
        assert hashlib.sha256(png.read_bytes()).hexdigest() == sha, png
    reference = "internal" if clip == "M_0076" else "upstream"
    for mode in (reference, "coherent"):
        value = float(rows[clip, mode]["masked_mae"])
        assert f"{value:.2f}" in slides and f"{value:.2f}" in notes
        if clip == "M_0058":
            warp = 1000 * float(rows[clip, mode]["warp_err_edit"])
            assert f"{warp:.2f}" in slides and f"{warp:.2f}" in notes
assert manifest["M_0058"]["recovery"]["supported_targets"] == 0
parts = re.split(r"\n## (?=\d\d )", notes.split("\n## 答疑")[0])[1:]
assert len(parts) == slides.count(r"\begin{frame}") == 12
elapsed = 0
for i, part in enumerate(parts, 1):
    title = part.splitlines()[0]
    idx, a, b, c, d = map(int, re.findall(r"\d+", title))
    assert idx == i and elapsed == 60*a + b and part.strip().splitlines()[-1].startswith("来源：")
    elapsed = 60*c + d
assert elapsed == 600
print("Verified upstream template, image scores, 240 paired records, three examples and 600 s of notes.")


def check_export():
    import posixpath
    import xml.etree.ElementTree as ET
    import zipfile

    import fitz
    from PIL import Image

    with fitz.open(here / "Out-of-the-Mask.pdf") as pdf, zipfile.ZipFile(here / "Out-of-the-Mask.pptx") as ppt:
        assert ppt.testzip() is None and len(pdf) == len(parts)
        assert len(ET.fromstring(ppt.read("ppt/presentation.xml")).find("{*}sldIdLst")) == len(parts)
        for i, (page, part) in enumerate(zip(pdf, parts), 1):
            assert abs(page.rect.width / page.rect.height - 16 / 9) < .001
            assert "刘宇阳" in page.get_text() and "谌令涵" in page.get_text()
            note = ET.fromstring(ppt.read(f"ppt/notesSlides/notesSlide{i}.xml"))
            paras = ["".join(t.text or "" for t in p.iter() if t.tag.endswith("}t"))
                     for p in note.findall(".//{*}p")]
            body = [line for line in part.strip().splitlines() if line]
            expected = ["Notes", *body[:-1], "Sources", body[-1][3:]]
            assert [line for line in paras if line] == expected, (i, paras)
            slide = ET.fromstring(ppt.read(f"ppt/slides/slide{i}.xml"))
            pic, = slide.findall(".//{*}pic")
            transform = pic.find(".//{*}xfrm")
            assert transform.find("{*}off").attrib == {"x": "0", "y": "0"}
            assert transform.find("{*}ext").attrib == {"cx": "12192000", "cy": "6858000"}
            rels = ET.fromstring(ppt.read(f"ppt/slides/_rels/slide{i}.xml.rels"))
            target, = [r.get("Target") for r in rels if r.get("Type").endswith("/image")]
            path = posixpath.normpath(posixpath.join("ppt/slides", target)).lstrip("/")
            scale = fitz.Matrix(1919.95/page.rect.width, 1079.95/page.rect.height)
            rendered = page.get_pixmap(matrix=scale, alpha=False)
            with Image.open(ppt.open(path)) as png:
                assert png.size == (1920, 1080)
                assert png.convert("RGB").tobytes() == rendered.samples, i
    print("All 12 PowerPoint slides match PDF pixels and all speaker notes match Markdown.")


if "--export" in sys.argv:
    check_export()
