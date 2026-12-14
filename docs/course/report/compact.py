"""Optional lossless PDF compaction after a XeLaTeX build. Requires PyMuPDF."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz


def check(test, message):
    if not test:
        raise RuntimeError(message)


def links(page):
    # Object numbers can change when repeated streams are merged.
    return [{k: v for k, v in link.items() if k != "xref"} for link in page.get_links()]


def compact(path):
    path = path.resolve(strict=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        reduced = Path(temp) / "report.pdf"
        with fitz.open(path) as doc:
            check(6 <= len(doc) <= 8, "Expected a 6–8 page course report")
            check(not doc.is_encrypted and not doc.embfile_count(), "Unexpected PDF container")
            check(all(abs(p.rect.width - 595.28) < 1 and abs(p.rect.height - 841.89) < 1
                      for p in doc), "Expected A4 throughout")
            check(all(doc.extract_font(xref)[3] for xref in
                      {font[0] for page in doc for font in page.get_fonts()}),
                  "Found an unembedded font")
            doc.save(reduced, garbage=4, deflate=True)
            with fitz.open(reduced) as other:
                check(doc.metadata == other.metadata and doc.get_toc() == other.get_toc()
                      and len(doc) == len(other), "PDF structure changed")
                for src, dst in zip(doc, other):
                    check(src.get_text() == dst.get_text() and links(src) == links(dst),
                          f"Text or links changed on page {src.number + 1}")
                    check(src.get_pixmap(matrix=fitz.Matrix(2, 2)).digest
                          == dst.get_pixmap(matrix=fitz.Matrix(2, 2)).digest,
                          f"Rendering changed on page {src.number + 1}")
            print(f"Verified {len(doc)} pages: text, links, bookmarks and rendered pixels at 144 dpi.")
        before, after = path.stat().st_size, reduced.stat().st_size
        if after < before:
            reduced.replace(path)
            print(f"{before:,} -> {after:,} bytes; no image resampling.")
        else:
            print("No further reduction; kept original file.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?", default=Path(__file__).with_name("report.pdf"))
    compact(parser.parse_args().pdf)
