"""Use a pinned, user-supplied Fudan course template locally; do not redistribute it."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REV = "96969d971dcac79943a0d13139a47cfa8cd64f5c"
BLOB = "bf3f9bbf721c9e13d206b1b8d0269283c6163b7b"
URL = f"https://raw.githubusercontent.com/huanhongxin/fudan-course-report-template/{REV}/report.tex"
OUT = HERE / "course-upstream.tex"


def prepare(raw):
    # Pin the *Git blob*, including its header, after normalizing Windows checkouts.
    raw = raw.replace(b"\r\n", b"\n")
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != BLOB:
        raise ValueError(f"Unexpected template blob {digest}; expected {BLOB} at {REV}")
    src = raw.decode("utf-8")
    pre, body = src.split(r"\begin{document}", 1)
    body = body.split(r"\end{titlepage}", 1)[0] + "\\end{titlepage}\n"
    # Use the upstream class, margins, text, section, header, listing and cover layout.
    # The course has two authors, no approved IDs/adviser fields and an English name.
    pre = pre.replace(r"\documentclass[", r"\documentclass[fontset=none,", 1)
    pre = pre.replace(r"\hypersetup", "\\input{course-info.tex}\n\\hypersetup", 1)
    pre = pre.replace("14pt", "16pt")
    body = body.replace(r"\zihao{1}", r"\zihao{3}", 1)
    rows = body.index(r"\begin{tabular}")
    end = body.index(r"\end{tabular}") + len(r"\end{tabular}")
    body = body[:rows] + r"\input{team.tex}" + body[end:]
    text = pre + "\\input{settings.tex}\n\\begin{document}\n" + body
    text += "\\pagenumbering{arabic}\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"Local Fudan course layout: {REV} ({digest}) -> {OUT.name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="Unmodified upstream report.tex (not this project's file)")
    group.add_argument("--fetch", action="store_true", help="Read only report.tex from the pinned upstream revision")
    args = cli.parse_args()
    if args.source:
        prepare(args.source.read_bytes())
    else:
        with urlopen(URL, timeout=30) as r:
            prepare(r.read())
