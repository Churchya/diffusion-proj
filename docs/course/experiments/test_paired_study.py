"""Independent consistency, boundary and no-donor tests for the paired pilot."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from aligned_background import recover_aligned_background
from archived_clips import DEV, TEST
from paired_study import measure


class AlignedSafety(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9001)
        base = self.rng.integers(0, 256, (95, 143, 3), dtype=np.uint8)
        self.frames = np.repeat(base[None], 5, axis=0)
        self.masks = np.zeros(self.frames.shape[:3], dtype=bool)
        self.masks[2, 24:71, 51:94] = True
        self.baseline = np.full_like(self.frames, 127)
        self.frames[self.masks] = (200, 0, 1)

    def expect_abstain(self, effects=None):
        old = self.baseline.copy()
        result, used = recover_aligned_background(self.frames, self.masks, self.baseline, effects)
        self.assertFalse(used.any())
        np.testing.assert_array_equal(result, old)
        np.testing.assert_array_equal(self.baseline, old)
        self.assertFalse(np.shares_memory(result, self.baseline))

    def test_never_visible(self):
        self.masks[:] = self.masks[2]
        self.frames[self.masks] = 15
        self.expect_abstain()

    def test_single_usable_source(self):
        self.masks[1:] = self.masks[2]
        self.frames[self.masks] = 15
        self.expect_abstain()

    def test_no_mask(self):
        self.masks[:] = False
        self.expect_abstain()

    def test_effects_veto(self):
        self.expect_abstain(np.repeat(self.masks[2:3], 5, axis=0))

    def test_new_scene(self):
        self.frames = self.rng.integers(0, 256, self.frames.shape, dtype=np.uint8)
        self.expect_abstain()

    def test_source_agreement_and_locality(self):
        observed = self.frames.copy()
        restored, used = recover_aligned_background(self.frames, self.masks, self.baseline)
        np.testing.assert_array_equal(self.frames, observed)
        self.assertGreater(used.sum(), .65*self.masks.sum())
        self.assertFalse(used[~self.masks].any())
        np.testing.assert_array_equal(restored[~self.masks], self.baseline[~self.masks])
        self.assertLess(np.abs(restored[2][used[2]].astype(float)-observed[0][used[2]]).mean(), 2.0)

    def test_temporal_skips_gap(self):
        mask = np.ones((3, 10, 10), dtype=bool)
        old = np.zeros((3, 10, 10, 3), dtype=np.uint8)
        pred = old.copy()
        pred[1], pred[2] = 50, 55
        s, data = measure(pred, old, mask, mask, old, np.array([18, 21, 22]))
        self.assertEqual(s["temporal"], 5.0)
        np.testing.assert_array_equal(data["overlap"], [0, 0, 100])


class StoredEvidence(unittest.TestCase):
    def test_frame_level_recalculation(self):
        dest = Path(__file__).parent / "paired"
        for split, expected in (("development", DEV), ("heldout", TEST)):
            doc = json.loads((dest/f"{split}.json").read_bytes())
            with (dest/f"{split}.csv").open(encoding="utf8", newline="") as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual([r["clip"] for r in doc["records"]], [f"M_{n:04d}" for n in expected])
            for record in doc["records"]:
                selected = [r for r in rows if r["clip"] == record["clip"]]
                frames = [int(r["frame"]) for r in selected]
                self.assertEqual(frames, [i for i in range(81) if split == "development" or i%20])
                for j, frame in enumerate(frames):
                    if j == 0 or frame != frames[j-1]+1:
                        self.assertEqual(int(selected[j]["adjacent_overlap"]), 0)
                total = sum(int(r["mask_pixels"]) for r in selected)
                overlap = sum(int(r["adjacent_overlap"]) for r in selected)
                for key in ("B", "V1", "V2"):
                    count = lambda suffix: sum(int(r[key+suffix]) for r in selected)
                    self.assertAlmostEqual(count("_l1")/(3*total), record[key]["mae"])
                    self.assertAlmostEqual(count("_temporal_l1")/(3*overlap), record[key]["temporal"])
                    self.assertAlmostEqual(count("_reused")/total, record[key]["coverage"])
                    self.assertEqual(record[key]["outside_channels"], 0)
                    bad = sum(int(r[key+"_l1"])-int(r["B_l1"]) > 3*int(r["mask_pixels"])
                              for r in selected)
                    self.assertEqual(bad, record[key]["worse_over_one"])


if __name__ == "__main__":
    unittest.main()
