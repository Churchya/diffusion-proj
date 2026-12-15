"""CPU integration checks. No checkpoint, CUDA device, network, or video codec."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import demo_cli
import video_osor as vo
from visible_refine import refine


def motion(n=5):
    flow = torch.zeros(1, 2, 32, 32)
    valid = torch.ones(1, 1, 32, 32)
    return {"flow_b": [None] + [flow]*(n-1), "flow_f": [flow]*(n-1) + [None],
            "valid_b": [None] + [valid]*(n-1), "valid_f": [valid]*(n-1) + [None]}


def scene():
    images = np.full((5, 32, 32, 3), 70, np.uint8)
    images[:, 0, 0, 0] = np.arange(5)
    masks = np.zeros(images.shape[:3], np.uint8)
    masks[2, 10:20, 10:20] = 255
    images[masks != 0] = 240
    old = images.copy()
    old[masks != 0] = 108
    return images, masks, old


class FakeModel:
    def predict_raw(self, frame, mask, noise, deterministic_vae, decode):
        return dict(z_lq=noise, z_pred=noise, alpha_latent=torch.zeros_like(noise[:, :1]))

    def decode_with_alpha(self, frame, mask, *args):
        return torch.where(mask.bool(), 146/255., frame), mask


class FakeFlow:
    def compute_sequence_flows(self, frames, masks, **kw):
        return motion(len(frames))


class Integration(unittest.TestCase):
    def cli(self, *args):
        frames, masks, _ = scene()
        def init(pipe, device, load_flow):
            self.assertTrue(load_flow)
            pipe.device = torch.device(device)
            pipe.osor, pipe.flow = FakeModel(), FakeFlow()
        cmd = ["demo_cli.py", "video", "--input", "in.mp4", "--mask", "mask.mp4",
               "--output", "out.mp4", "--device", "cpu", *args]
        with patch.object(vo.VideoOSORPipeline, "__init__", init), \
             patch.object(vo, "read_video_rgb", return_value=(frames, 23.976)), \
             patch.object(vo, "read_mask_video", return_value=masks), \
             patch.object(vo, "write_video_rgb") as writer, patch.object(sys, "argv", cmd), \
             contextlib.redirect_stdout(io.StringIO()):
            demo_cli.main()
        writer.assert_called_once()
        self.assertEqual(writer.call_args.args[1], Path("out.mp4"))
        self.assertEqual(writer.call_args.kwargs["fps"], 23.976)
        return writer.call_args.args[0]

    def test_three_pass_cli_default_and_opt_in(self):
        frames, masks, old = scene()
        with patch("visible_refine.refine", side_effect=AssertionError("must not run")):
            baseline = self.cli()
        np.testing.assert_array_equal(baseline, old)
        corrected = self.cli("--visible-refine")
        self.assertTrue(np.all(corrected[masks != 0] == 70))
        np.testing.assert_array_equal(corrected[masks == 0], baseline[masks == 0])
        np.testing.assert_array_equal(corrected[:, 0, 0, 0], np.arange(5))

    def test_nonzero_camera_pan_samples_the_correct_coordinates(self):
        raw, mask, old = scene()
        flow = motion()
        background = np.arange(32, dtype=np.uint8)[None, :, None] * 6
        for t in range(5):
            raw[t] = np.roll(background, 2 * (t - 2), axis=1)
        expected = raw.copy()
        old[:] = raw
        old[mask != 0] = 230
        raw[mask != 0] = 255
        for direction, dx in (("b", -2), ("f", 2)):
            for t, field in enumerate(flow["flow_" + direction]):
                if field is not None:
                    shifted = field.clone()
                    shifted[:, 0] = dx
                    flow["flow_" + direction][t] = shifted
        np.testing.assert_array_equal(refine(raw, mask, old, flow), expected)

    def test_clean_and_ambiguous(self):
        raw, mask, old = scene()
        clean = old.copy()
        clean[mask != 0] = 70
        np.testing.assert_array_equal(refine(raw, mask, clean, motion()), clean)
        raw[3:] = old[3:] = 93
        np.testing.assert_array_equal(refine(raw, mask, old, motion()), old)

    def test_permanent_mask_and_missing_flow(self):
        raw, mask, old = scene()
        np.testing.assert_array_equal(refine(raw, mask, old, None), old)
        mask[:] = mask[2].copy()
        np.testing.assert_array_equal(refine(raw, mask, old, motion()), old)

    def test_broken_cycle_and_edited_donors(self):
        raw, mask, old = scene()
        bad = motion()
        bad["flow_f"][2] = torch.ones_like(bad["flow_f"][2])
        np.testing.assert_array_equal(refine(raw, mask, old, bad), old)
        old[:2] = 120
        np.testing.assert_array_equal(refine(raw, mask, old, motion()), old)

    def test_two_sided_multi_hop_and_alignment(self):
        raw, mask, old = scene()
        mask[1:4] = mask[2].copy()
        raw[mask != 0] = 225
        old[mask != 0] = 144
        out = refine(raw, mask, old, motion())
        self.assertTrue(np.all(out[mask != 0] == 70))
        with self.assertRaises(ValueError):
            refine(raw, mask[:2], old, motion())


if __name__ == "__main__":
    unittest.main()
