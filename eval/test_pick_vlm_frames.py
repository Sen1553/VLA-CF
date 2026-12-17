"""Offline frame selection, source integrity and Windows review fallback."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import h5py

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_vlm_frames import FrameReader
from eval.test_build_pick_preferences import read_rows, write_source
from eval.visualize_pick_windows import _jpeg, build_report


class FrameReaderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.raw, self.pref, self.page = root / "picks.hdf5", root / "prefs", root / "窗口.html"
        write_source(self.raw)

    def build(self, endpoints=False):
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.raw, output_dir=self.pref))
            build_report(self.pref, self.page, endpoints_only=endpoints)
        return [r for r in read_rows(self.pref, "windows") if r["trajectory_id"] == "demo_0"]

    def test_cameras_and_boundaries_have_identical_data_without_raw_files(self):
        first, second, tail = self.build(endpoints=True)
        with FrameReader(self.pref) as reader:
            self.assertEqual(reader.info(first), {"task": "fixture", "first_close": 13, "offsets": [0, 5, 10]})
            self.assertEqual(reader.info(second)["offsets"], [-5, 0, 5])
            self.assertEqual(reader.info(tail)["offsets"], [])
            with self.assertRaisesRegex(ValueError, "excluded"):
                reader.frames(tail)
            with self.assertRaisesRegex(ValueError, "identity"):
                reader.frames(dict(first, window_start=5))
            frames = reader.frames(first)
            with h5py.File(self.raw, "r") as handle:
                for t in (0, 5, 10):
                    self.assertEqual(frames[t], tuple(_jpeg(handle["data/demo_0/" + cam][t])
                                                      for cam in ("image", "wrist_image")))
        self.raw.rename(self.raw.with_suffix(".unavailable"))
        with FrameReader(self.pref, self.page) as reader:
            self.assertEqual(reader.frames(first), frames)
            self.assertEqual(reader.frames(second), {k - 5: v for k, v in frames.items()})

    def test_no_contact_or_closing_event_as_future_context(self):
        with h5py.File(self.raw, "r+") as handle:
            handle["data/demo_0/label_evidence/grasp_contact"][9, 0] = True
            g = handle["data/demo_1"]
            g["actions"][9:, 6] = 1.
            g["policy_queries/query_000001/actions"][4, 6] = 1.
            g["policy_queries/query_000002/actions"][:5, 6] = 1.
        first, second, _ = self.build()
        closing = next(w for w in read_rows(self.pref, "windows")
                       if w["trajectory_id"] == "demo_1" and w["window_start"] == 0)
        for page in (None, self.page):
            with FrameReader(self.pref, page) as reader:
                self.assertEqual(list(reader.frames(first)), [0, 5])
                self.assertEqual(reader.info(second)["offsets"], [])
                self.assertEqual(reader.info(closing)["first_close"], 10)
                self.assertEqual(list(reader.frames(closing)), [0, 5])

    def test_source_hash_enforced(self):
        self.build()
        with h5py.File(self.raw, "r+") as handle:
            handle["data/demo_0/wrist_image"][0] = 255
        with self.assertRaisesRegex(ValueError, "mismatch"), FrameReader(self.pref):
            pass

    def test_html_identity_and_jpeg_checks(self):
        first, _, _ = self.build()
        html = self.page.read_text(encoding="utf8")
        for old, new in (('"query":0,', '"query":8,'), ('"version":"directional_approach_v2"', '"version":"old"'),
                         ('"target":"milk_1"', '"target":"ketchup_1"'),
                         ('"data:image/jpeg;base64,', '"https://example.org/')):
            with self.subTest(field=old):
                self.assertIn(old, html)
                self.page.write_text(html.replace(old, new, 1), encoding="utf8")
                with self.assertRaises(ValueError), FrameReader(self.pref, self.page) as reader:
                    reader.frames(first)


if __name__ == "__main__":
    unittest.main()
