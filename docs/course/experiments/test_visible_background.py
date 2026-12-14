"""CPU-only sanity checks for the experimental background retrieval pass."""
import unittest
import numpy as np

from visible_background import recover_visible_background


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261215)
        bg = self.rng.integers(0, 256, size=(96, 142, 3), dtype=np.uint8)
        self.frames = np.repeat(bg[None], 5, axis=0)
        self.masks = np.zeros(self.frames.shape[:3], dtype=np.uint8)
        self.masks[2, 30:65, 50:85] = 255
        self.frames[self.masks > 0] = [192, 10, 25]
        self.fallback = self.frames.copy()
        self.fallback[self.masks > 0] = 125

    def _expect_fallback(self, effects=None):
        result, used = recover_visible_background(
            self.frames, self.masks, self.fallback, effects
        )
        self.assertFalse(used.any())
        np.testing.assert_array_equal(result, self.fallback)
        self.assertFalse(np.shares_memory(result, self.fallback))

    def test_no_visible_donor(self):
        self.masks[:] = self.masks[2]
        self.frames[self.masks != 0] = 127
        self.fallback[self.masks != 0] = self.rng.integers(
            0, 256, (np.count_nonzero(self.masks), 3), dtype=np.uint8
        )
        self._expect_fallback()

    def test_one_observation_is_not_enough(self):
        self.masks[1:] = self.masks[2]
        self.frames[self.masks != 0] = 20
        self._expect_fallback()

    def test_disagreeing_observations(self):
        self.frames = self.frames[1:4]
        self.masks = self.masks[1:4]
        self.fallback = self.fallback[1:4]
        self.frames[0, 30:65, 50:85] = 0
        self.frames[2, 30:65, 50:85] = 255
        self._expect_fallback()

    def test_shadow_veto(self):
        effects = np.zeros_like(self.masks, dtype=bool)
        effects[:, 30:65, 50:85] = True
        self._expect_fallback(effects)

    def test_hard_cut_without_matching_background(self):
        self.frames = self.rng.integers(0, 256, self.frames.shape, dtype=np.uint8)
        self._expect_fallback()

    def test_flat_region_without_geometry(self):
        self.frames[:] = 100
        self._expect_fallback()

    def test_no_mask(self):
        self.masks.fill(0)
        self._expect_fallback()

    def test_short_clip(self):
        self.frames, self.masks, self.fallback = (
            a[1:3] for a in (self.frames, self.masks, self.fallback)
        )
        self._expect_fallback()

    def test_moving_occluder_and_camera_translation(self):
        bg = self.rng.integers(0, 256, (110, 170, 3), dtype=np.uint8)
        ref = np.stack([bg[y:y+96, x:x+142] for x,y in
                        ((2, 5), (4, 1), (11, 3), (8, 6), (0, 3))])
        masks = np.zeros(ref.shape[:3], dtype=bool)
        for t in range(5):
            masks[t, 28:69, 12+21*t:31+21*t] = True
        frames = ref.copy()
        frames[masks] = [191, 22, 19]
        baseline = frames.copy()
        baseline[masks] = 125
        out, used = recover_visible_background(frames, masks, baseline)
        np.testing.assert_array_equal(out[~masks], baseline[~masks])
        np.testing.assert_array_equal(out[used], ref[used])
        self.assertGreaterEqual(used.sum() / masks.sum(), 0.60)
        self.assertLessEqual(np.abs(out[masks].astype(float)-ref[masks]).mean(),
                             0.5 * np.abs(baseline[masks].astype(float)-ref[masks]).mean())
        np.testing.assert_array_equal(frames[masks][0], [191, 22, 19])

    def test_shape_contract(self):
        with self.assertRaises(ValueError):
            recover_visible_background(self.frames, self.masks[:1], self.fallback)
        with self.assertRaises(ValueError):
            recover_visible_background(self.frames, self.masks, self.fallback[:-1])
        with self.assertRaises(ValueError):
            recover_visible_background(self.frames, self.masks, self.fallback, self.masks[:1])
        with self.assertRaises(ValueError):
            recover_visible_background(self.frames.astype(float), self.masks, self.fallback)


if __name__ == "__main__":
    unittest.main()
