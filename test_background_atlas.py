"""CPU checks for coherent video removal. No assets or GPU needed."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

import demo_cli
import video_osor as vo
from background_atlas import _paired, _enough_support, _unchanged_footprints, refine_atlas


def scene(pan=0):
    """An object moves away: only future frames expose the first masked area."""
    n, h, w = 8, 128, 160
    rng = np.random.default_rng(23)
    # Include strong texture so that a wrong camera transform cannot pass.
    plane = rng.integers(30, 210, size=(h, w + n * pan, 3), dtype=np.uint8)
    clean = np.stack([plane[:, i * pan:i * pan + w] for i in range(n)])
    mask = np.zeros(clean.shape[:3], np.uint8)
    mask[:3, 44:78, 60:90] = 255
    masked = clean.copy()
    masked[mask != 0] = 250
    # Deliberately different *outside* the mask: preserving source instead of
    # preserving the baseline would accidentally undo previous effects work.
    baseline = masked.copy()
    baseline[:, 8:18, 8:18] = 22  # a removed effect, far from the moving object
    baseline[mask != 0] = 127
    return masked, mask, baseline, clean


class Atlas(unittest.TestCase):
    def test_only_visible_in_future(self):
        src, mask, old, clean = scene()
        out = refine_atlas(src, mask, old)
        np.testing.assert_array_equal(out[mask == 0], old[mask == 0])
        np.testing.assert_array_equal(out[:3, 47:75, 63:87], clean[:3, 47:75, 63:87])
        # First interior pixel blends 25% observed texture; outside is untouched.
        border = 0.75 * old[:3, 44, 60] + 0.25 * clean[:3, 44, 60]
        np.testing.assert_array_equal(out[:3, 44, 60], np.rint(border))
        # The same property should hold for evidence only in the past.
        reverse = refine_atlas(src[::-1], mask[::-1] != 0, old[::-1])
        np.testing.assert_array_equal(reverse[::-1], out)
        self.assertTrue(np.all(src[mask != 0] == 250))
        self.assertTrue(np.all(old[mask != 0] == 127))

    def test_bilinear_donors_reject_a_single_edited_corner(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        for i, j in np.ndindex(2, 2):
            for channel in range(3):
                edited = image.copy()
                edited[i, j, channel] = 12
                self.assertTrue(_unchanged_footprints(image, edited)[0, 0])
                edited[i, j, channel] = 13
                self.assertFalse(_unchanged_footprints(image, edited)[0, 0])
                self.assertFalse(_unchanged_footprints(edited, image)[0, 0])
                edited[i, j, channel] = 255  # uint8 wraparound must not pass
                self.assertFalse(_unchanged_footprints(image, edited)[0, 0])

    def test_repeated_unmasked_shadow_is_not_background(self):
        src, mask, old, _ = scene()
        # Five frames show the identical dark patch. Consensus alone would
        # put the shadow back even though the model removed it in each donor.
        src[3:, 44:78, 60:90] = 5
        old[3:, 44:78, 60:90] = 180
        np.testing.assert_array_equal(refine_atlas(src, mask, old), old)
        # Same RGB values, but now this is an unedited black texture.
        old[3:, 44:78, 60:90] = 5
        output = refine_atlas(src, mask, old)
        self.assertTrue(np.all(output[:3, 48:74, 64:86] == 5))

    def test_pan_uses_registered_pixels(self):
        src, mask, old, clean = scene(pan=2)
        result = refine_atlas(src, mask, old)
        active = mask != 0
        before = np.abs(old[active].astype(float) - clean[active]).mean()
        after = np.abs(result[active].astype(float) - clean[active]).mean()
        self.assertLess(after, 0.25 * before)
        np.testing.assert_array_equal(result[~active], old[~active])

    def test_no_visible_background(self):
        src, mask, old, _ = scene()
        mask[:] = mask[0].copy()
        src[mask != 0] = 250
        np.testing.assert_array_equal(refine_atlas(src, mask, old), old)
        mask[:] = 0
        np.testing.assert_array_equal(refine_atlas(src, mask, old), old)

    def test_insufficient_or_conflicting_votes(self):
        src, mask, old, _ = scene()
        # Two donors, even if both agree, do not establish consensus.
        np.testing.assert_array_equal(refine_atlas(src[:5], mask[:5], old[:5]), old[:5])
        for i, value in enumerate((10, 50, 90, 130, 170), start=3):
            src[i, 44:78, 60:90] = value
        np.testing.assert_array_equal(refine_atlas(src, mask, old), old)

    def test_unreliable_registration(self):
        src, mask, old, _ = scene()
        src[:] = 60
        np.testing.assert_array_equal(refine_atlas(src, mask, old), old)

    def test_isolated_or_sparse_support_is_not_a_track(self):
        trusted = np.array([True, False, True, True, False, True, False])
        np.testing.assert_array_equal(_paired(trusted), [False, False, True, True, False, False, False])
        self.assertTrue(_enough_support(2, 3))
        self.assertFalse(_enough_support(3, 5))
        src, mask, old, _ = scene()
        with patch("background_atlas._register", return_value=(
                np.repeat(np.eye(3)[None], 8, axis=0),
                np.array([False, False, True, True, True, True, True, True]))):
            np.testing.assert_array_equal(refine_atlas(src, mask, old), old)

    def test_scattered_pixels_cannot_switch_on_the_transfer(self):
        src, mask, old, _ = scene()
        mask[:, :, :] = 0
        mask[:3, 54:60, 60:66] = 255
        src[:3][mask[:3] != 0] = 250
        info = {}
        np.testing.assert_array_equal(refine_atlas(src, mask, old, audit=info), old)
        self.assertEqual(info["supported_targets"], 0)

    def test_reject_bad_inputs_or_invalid_mode(self):
        src, mask, old, _ = scene()
        with self.assertRaises(ValueError):
            refine_atlas(src, mask[:-1], old)
        with self.assertRaises(TypeError):
            refine_atlas(src.astype(np.float32), mask, old)
        for config in (vo.VideoOSORConfig(mode="vanilla", atlas_refine=True),
                       vo.VideoOSORConfig(mode="coherent", atlas_refine=True),
                       vo.VideoOSORConfig(mode="coherent", visible_refine=True),
                       vo.VideoOSORConfig(visible_refine=True, atlas_refine=True)):
            with self.assertRaises(ValueError):
                vo.VideoOSORPipeline.process_sequence(None, src, mask, config)


class _FakeOSOR:
    def predict_raw(self, frame, mask, noise, deterministic_vae, decode):
        return dict(z_lq=noise, z_pred=noise, alpha_latent=torch.zeros_like(noise[:, :1]))

    def __init__(self):
        self.index = 0

    def decode_with_alpha(self, frame, mask, *args):
        # Vary the raw prediction so dropping temporal fusion is detectable.
        value = (100 + self.index * 20) / 255.0
        self.index += 1
        return torch.where(mask.bool(), value, frame), mask


class _StaticCamera:
    def compute_sequence_flows(self, frames, masks, **kwargs):
        n, _, h, w = frames.shape
        flow = torch.zeros(1, 2, h, w)
        valid = torch.ones(1, 1, h, w)
        return {"flow_b": [None] + [flow] * (n - 1), "flow_f": [flow] * (n - 1) + [None],
                "valid_b": [None] + [valid] * (n - 1), "valid_f": [valid] * (n - 1) + [None]}


class CommandLine(unittest.TestCase):
    def run_cli(self, *extra):
        src, mask, _, _ = scene()

        def fake_init(pipe, device, load_flow):
            pipe.device = torch.device(device)
            pipe.osor = _FakeOSOR()
            pipe.flow = _StaticCamera() if load_flow else None

        argv = ["demo_cli.py", "video", "--input", "input.mp4", "--mask", "mask.mp4",
                "--output", "out.mp4", "--device", "cpu", *extra]
        with patch.object(vo.VideoOSORPipeline, "__init__", fake_init), \
                patch.object(vo, "read_video_rgb", return_value=(src, 16)), \
                patch.object(vo, "read_mask_video", return_value=mask), \
                patch.object(vo, "write_video_rgb") as write, patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            demo_cli.main()
        write.assert_called_once()
        return write.call_args.args[0]

    def test_entry_point_and_default(self):
        src, mask, _, clean = scene()
        with patch("background_atlas.refine_atlas", side_effect=AssertionError("not opted in")):
            old = self.run_cli()
        np.testing.assert_array_equal(old[mask == 0], src[mask == 0])
        self.assertTrue(np.any(old[mask != 0] != clean[mask != 0]))
        output = self.run_cli("--atlas-refine")
        np.testing.assert_array_equal(output[:3, 47:75, 63:87], clean[:3, 47:75, 63:87])
        np.testing.assert_array_equal(output[mask == 0], old[mask == 0])

    def test_coherent_one_pass_file_pipeline(self):
        src, mask, _, clean = scene()
        old = self.run_cli("--mode", "ours")
        # Frame 1 fuses 100 and 120 equally; the in-mask boundary retains
        # some of that value when the observed texture is blended back.
        self.assertEqual(int(old[1, 44, 60, 0]), 110)
        expected = refine_atlas(src, mask, old)
        output = self.run_cli("--mode", "coherent")
        np.testing.assert_array_equal(output, expected)
        np.testing.assert_array_equal(output[:3, 47:75, 63:87], clean[:3, 47:75, 63:87])
        np.testing.assert_array_equal(output[mask == 0], old[mask == 0])

    def test_coherent_rejects_extra_flags(self):
        for option in ("--visible-refine", "--atlas-refine"):
            with self.assertRaises(SystemExit) as error:
                self.run_cli("--mode", "coherent", option)
            self.assertEqual(error.exception.code, 2)

    def test_missing_scipy_fails_before_loading_model(self):
        for args in (("--atlas-refine",), ("--mode", "coherent")):
            with patch.object(demo_cli, "find_spec", return_value=None), self.assertRaises(SystemExit) as error:
                self.run_cli(*args)
            self.assertEqual(error.exception.code, 2)

    def test_exclusive_flags(self):
        for args in (("--mode", "vanilla"), ("--visible-refine",)):
            with self.assertRaises(SystemExit) as error:
                self.run_cli("--atlas-refine", *args)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
