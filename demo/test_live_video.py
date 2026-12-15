"""Local video route regressions. Run: python -m unittest demo.test_live_video"""
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from demo import live_video, server


class VideoTests(unittest.TestCase):
    def setUp(self):
        patches = [
            patch.object(server, "PRELOAD", True),
            patch.object(server, "VIDEO_PIPE", SimpleNamespace(flow=object())),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)
        self.source, self.mask = [
            (server.SITE / "plates" / f"M_0043-{kind}.mp4").read_bytes()
            for kind in ("videos", "masks")
        ]

    def submit(self, source=None, mask=None, headers=None):
        files = {
            "video": ("input.mp4", self.source if source is None else source, "video/mp4"),
            "mask": ("mask.mp4", self.mask if mask is None else mask, "video/mp4"),
        }
        return self.client.post("/api/remove-video", files=files,
                                headers={"X-Video-OSOR": "1"} if headers is None else headers)

    def test_no_model_or_preview(self):
        self.assertTrue(self.client.get("/api/status").json()["video"])
        with patch.object(server, "PRELOAD", False):
            self.assertFalse(self.client.get("/api/status").json()["video"])
            self.assertEqual(self.submit().status_code, 503)
        with patch.object(server, "VIDEO_PIPE", None):
            self.assertEqual(self.submit().status_code, 503)

    def test_require_explicit_submission(self):
        self.assertEqual(self.submit(headers={}).status_code, 400)

    def test_shared_gpu_lock(self):
        with server.INFERENCE_LOCK:
            self.assertEqual(self.submit().status_code, 409)

    def test_upload_size_and_cleanup(self):
        with patch.object(live_video, "MAX_BYTES", len(self.mask)):
            self.assertEqual(self.submit().status_code, 413)
        self.assertEqual(self.submit(mask=b"").status_code, 400)
        self.assertFalse(server.INFERENCE_LOCK.locked())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_real_container_roundtrip_and_bad_inputs(self):
        # Only GPU prediction is mocked. Exercise real multipart, ffprobe, paired
        # decode, mask validation, encoding, content type and cleanup.
        with patch.object(live_video, "_infer", side_effect=lambda pipe, x, m: x) as infer:
            self.assertEqual(self.submit(mask=b"not a video").status_code, 400)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bad.mp4"
                import numpy as np
                dark = np.zeros((41, 288, 512, 3), dtype=np.uint8)
                self.assertEqual(self.submit(mask=live_video._encode(dark, 8, path)).status_code, 400)
                short = live_video._encode(dark[:3], 8, path.with_name("short.mp4"))
                self.assertEqual(self.submit(mask=short).status_code, 400)
                wrong_rate = live_video._encode(dark, 12, path.with_name("wrong-rate.mp4"))
                self.assertEqual(self.submit(mask=wrong_rate).status_code, 400)
                wrong_size = live_video._encode(dark[:, :, :256], 8, path.with_name("wrong-size.mp4"))
                self.assertEqual(self.submit(mask=wrong_size).status_code, 400)
                long = live_video._encode(np.concatenate([dark, dark]), 8, path.with_name("long.mp4"))
                self.assertEqual(self.submit(source=long).status_code, 400)
                infer.assert_not_called()
                response = self.submit()
                self.assertEqual(response.status_code, 200, response.text[:40] if not response.is_success else "")
                self.assertEqual(response.headers["content-type"], "video/mp4")
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(response.headers["x-frames"], "41")
                out = path.with_name("result.mp4")
                out.write_bytes(response.content)
                self.assertEqual(live_video._probe(out), (512, 288, 8))
                self.assertEqual(len(live_video._decode(out, 512, 288)), 41)
                frames, masks = infer.call_args.args[1:]
                self.assertEqual(frames.shape[:3], masks.shape)
                self.assertEqual(set(np.unique(masks)), {0, 255})
        self.assertFalse(server.INFERENCE_LOCK.locked())

    def test_timeout_releases_lock(self):
        with patch.object(live_video, "_read_pair", return_value=(None, None, 8)), \
                patch.object(live_video, "_infer", side_effect=TimeoutError):
            self.assertEqual(self.submit().status_code, 504)
        self.assertFalse(server.INFERENCE_LOCK.locked())
