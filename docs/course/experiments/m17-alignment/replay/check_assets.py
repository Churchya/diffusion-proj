"""Verify the published M17 native crops without decoding the source movies."""
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image


def verify(folder=Path(__file__).resolve().parent.parent):
    name = "DEV_M17_f72"
    meta = json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))
    for ext in ("png", "webp"):
        if sha256((folder / (name + "." + ext)).read_bytes()).hexdigest() != meta[ext + "_sha256"]:
            raise ValueError(f"Unexpected {ext} checksum")
    if (meta["ids"] != list(range(68, 77)) or meta["duration_ms"] != [63, 62] * 4 + [63]
            or meta["xywh_after_top_trim33"] != [42, 10, 144, 175]
            or meta["top"] != 49 or meta["lefts"] != [10, 164, 318, 472, 626]):
        raise ValueError("Unexpected crop or playback specification")
    with Image.open(folder / (name + ".webp")) as video, Image.open(folder / (name + ".png")) as still:
        if video.n_frames != 9 or video.size != (780, 234) or still.size != video.size:
            raise ValueError("Unexpected frame count or image size")
        for n, index in enumerate(meta["ids"]):
            video.seek(n)
            image = video.convert("RGB")
            if video.info["duration"] != meta["duration_ms"][n]:
                raise ValueError(f"Frame duration mismatch: {index}")
            if index == 72 and image.tobytes() != still.convert("RGB").tobytes():
                raise ValueError("The still does not equal frame 72")
            for j, left in enumerate(meta["lefts"]):
                raw = image.crop((left, 49, left + 144, 224)).tobytes()
                if sha256(raw).hexdigest() != meta["panel_sha256"][n][j]:
                    raise ValueError(f"Unexpected pixels: frame {index}, panel {j}")
    print("M_0017: verified PNG, WebP, frame timing and 45 native crops.")


if __name__ == "__main__":
    verify()
