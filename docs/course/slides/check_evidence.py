"""Audit numeric slides against tracked evidence; no inference or network."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
examples = here.parents[2] / "examples"
results = here.parent / "experiments/challengers/results"
slides = (here / "main.tex").read_text("utf8") + (here / "closing.tex").read_text("utf8")


def read(path):
    return json.loads(path.read_text("utf8"))


def row(*cells):
    target = " & ".join(cells)
    if target not in slides:
        raise ValueError(target)


images = read(examples / "corne_comparison4.json")["mask_conditions"]["object"]
assert images["images_per_method"] == 218
for key in ["sdxl", "objectclear", "osor", "osor_alpha"]:
    row(*(format(images[k][key], fmt) for k, fmt in
          [("psnr_full", ".2f"), ("psnr_object", ".2f"), ("outside_mae", ".5f")]))

video = read(examples / "prove_m_summary.json")
for key in ["vanilla", "mod1_alpha", "pixel_flow", "ours"]:
    v = video[key]
    assert v["videos"] == 80
    row(format(1000 * v["warp_err_edit"]["mean"], ".2f"),
        format(v["outside_mae"]["median"], ".5f"), format(v["tlpips"]["mean"], ".5f"))

for pool in ["archive", "confirmation"]:
    def scores(variant):
        return read(results / (variant + "-" + pool) / "result.json")["evaluation"]["means"]
    guard = scores("guard")
    v2 = scores("v2")
    row(*(format(entry["mae"], ".3f") for entry in [guard["B"], v2["X"], guard["X"]]))
print("Verified all ten comparison rows against their original tables.")
