"""Create a 16:9 PowerPoint with faithful Beamer pages and timed presenter notes.

Run after xelatex. Requires PyMuPDF and python-pptx. No network, model or GPU.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import fitz
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parent
STEM = ROOT / "Out-of-the-Mask"
W, H = 1920, 1080


def notes():
    source = (ROOT / "speaker-notes.md").read_text(encoding="utf-8-sig")
    source = source.split("\n## 答疑", 1)[0]
    items = re.split(r"^## (?=\d\d )", source, flags=re.M)[1:]
    previous = 0
    for i, item in enumerate(items, 1):
        head, _, body = item.strip().partition("\n")
        match = re.match(r"(\d\d) .+? (\d\d):(\d\d)–(\d\d):(\d\d)$", head)
        if match is None:
            raise ValueError(f"Invalid speaker note heading: {head}")
        n, a, b, c, d = map(int, match.groups())
        assert n == i and a * 60 + b == previous
        previous = c * 60 + d
        yield head, body.strip().replace(chr(96), "").replace("**", "")
    assert previous == 10 * 60, "Schedule must end at 10:00"


def main():
    items = list(notes())
    result = Presentation()
    result.slide_width = Inches(40 / 3)
    result.slide_height = Inches(7.5)
    pdf = STEM.with_suffix(".pdf")
    # The TeX layout deliberately reuses the same large contact sheets. Some
    # xdvipdfmx versions store every view as a new image XObject. Coalesce
    # identical streams without resampling, and verify all pages before saving.
    with fitz.open(pdf) as original:
        packed = original.tobytes(garbage=4, deflate=True)
        with fitz.open(stream=packed, filetype="pdf") as proof:
            assert len(proof) == len(original) == len(items)
            for before, after in zip(original, proof):
                assert before.rect == after.rect
                assert before.get_text() == after.get_text()
                assert before.get_pixmap().digest == after.get_pixmap().digest
    if len(packed) < pdf.stat().st_size:
        tmp = pdf.with_suffix(".verified.tmp")
        tmp.write_bytes(packed)
        tmp.replace(pdf)
    with fitz.open(pdf) as doc:
        assert len(doc) == len(items)
        result.core_properties.title = doc.metadata["title"]
        result.core_properties.author = doc.metadata["author"]
        result.core_properties.subject = doc.metadata["subject"]
        result.core_properties.comments = "Beamer projection copy. Edit main.tex and re-export."
        for page, (heading, body) in zip(doc, items):
            box = page.rect
            assert abs(box.width / box.height - W / H) < 0.001
            scale = fitz.Matrix((W - 0.05) / box.width, (H - 0.05) / box.height)
            pix = page.get_pixmap(matrix=scale, alpha=False, colorspace=fitz.csRGB)
            assert (pix.width, pix.height) == (W, H)
            slide = result.slides.add_slide(result.slide_layouts[6])
            slide.name = heading
            picture = slide.shapes.add_picture(
                io.BytesIO(pix.tobytes("png")), 0, 0, result.slide_width, result.slide_height
            )
            picture.name = heading
            picture._element.nvPicPr.cNvPr.set("descr", " ".join(page.get_text().split()))
            slide.notes_slide.notes_text_frame.text = heading + "\n\n" + body
    out = STEM.with_suffix(".pptx")
    result.save(out)
    with zipfile.ZipFile(out) as files:
        assert files.testzip() is None
    replay = Presentation(out)
    assert len(replay.slides) == len(items)
    for slide, (heading, body) in zip(replay.slides, items):
        assert slide.notes_slide.notes_text_frame.text == heading + "\n\n" + body
        assert len(slide.shapes) == 1 and slide.shapes[0].image.size == (W, H)
    print(f"{out.name}: {len(items)} slides, {W}x{H}, notes 00:00–10:00 validated")


if __name__ == "__main__":
    main()
