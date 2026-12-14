"""Portrait/landscape and panel-order regression checks for the pinned montages."""
from pathlib import Path
import json
import struct
import unittest

import numpy as np
from PIL import Image

import archived_clips as ac


class LayoutTests(unittest.TestCase):
    def test_yuv_plane_boundaries(self):
        for height, width in ((512, 1368), (912, 768)):
            ph, pw = height//2, width//3
            y = np.zeros((height, width), dtype=np.uint8)
            u = np.full((height//2, width//2), 128, dtype=np.uint8)
            v = u.copy()
            for i in range(6):
                row, col = divmod(i, 3)
                y[row*ph:(row+1)*ph, col*pw:(col+1)*pw] = 42 + 20*i
                y[row*ph:row*ph+33, col*pw:(col+1)*pw] = 255
                u[row*ph//2:(row+1)*ph//2, col*pw//2:(col+1)*pw//2] += 2*i
                v[row*ph//2:(row+1)*ph//2, col*pw//2:(col+1)*pw//2] -= 3*i
            packed = np.concatenate([y.ravel(), u.ravel(), v.ravel()])[None]
            for i in range(6):
                row, col = divmod(i, 3)
                rgb = ac._to_rgb(packed, col*pw, row*ph, [0], (height, width))
                self.assertEqual(rgb.shape, (1, ph-33, pw, 3))
                value = 298 * (42+20*i-16) + 128
                expected = [(value-409*3*i)>>8, (value-100*2*i+208*3*i)>>8,
                            (value+516*2*i)>>8]
                np.testing.assert_array_equal(rgb[0,0,0], expected)
                self.assertTrue(np.all(rgb == expected))

    def test_pinned_panel_dimensions(self):
        folder = Path(__file__).resolve().parent
        for split in ("development", "heldout"):
            doc = json.loads((folder/"paired"/f"{split}.json").read_text())
            for row in doc["records"]:
                cid = int(row["clip"][2:])
                portrait = cid in (5, 13, 38)
                expected = [423, 256] if portrait else [223, 456]
                self.assertEqual(row["panel_hw_after_trim"], expected)
                self.assertEqual(row["blob"], ac.CLIPS[cid])

    def test_pinned_file_metadata_matches_png(self):
        base = Path("examples/prove_m")
        if not (base / "M_0001_compare.mp4").is_file():
            self.skipTest("Run from repo root to check archived media")
        for cid in ac.CLIPS:
            data = (base / f"M_{cid:04d}_compare.mp4").read_bytes()
            h, w = ac.grid_shape(cid, data)
            with Image.open(base / f"M_{cid:04d}_filmstrip.png") as sheet:
                self.assertEqual((w//3, h//2), (sheet.width//5, sheet.height//5))
            # Swapping to an ID with the other orientation must be detected.
            with self.assertRaises(ValueError):
                ac.grid_shape(1 if cid in (5,13,38) else 5, data)

    def test_conflicting_dimension_boxes_fail_closed(self):
        # Minimal synthetic metadata sufficient for the pinned-file validator.
        b = bytearray(100)
        b[:4] = b"moov"
        struct.pack_into(">I4sII", b, 4, 16, b"tkhd", 768<<16, 912<<16)
        b[20:24] = b"stsd"
        b[36:40] = b"avc1"
        struct.pack_into(">HH", b, 64, 768, 912)
        self.assertEqual(ac.grid_shape(5, b), (912, 768))
        struct.pack_into(">HH", b, 64, 1368, 512)
        with self.assertRaises(ValueError):
            ac.grid_shape(5, b)


if __name__ == "__main__":
    unittest.main()
