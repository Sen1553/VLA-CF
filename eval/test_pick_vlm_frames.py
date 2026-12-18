"""Offline frame selection, source integrity and Windows review fallback."""

import contextlib
import io
import json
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
            context = reader.start_context(first)
            self.assertEqual(context["relative_mm"]["milk_1"], [-200., 250., 0.])
            self.assertEqual(context["initial_distance_mm"], 320.1562)
            self.assertEqual(context["delta_mm"], [-90., 250., 0.])
            later = reader.start_context(second)
            self.assertEqual(later["initial_distance_mm"], context["initial_distance_mm"])
            self.assertEqual(later["delta_mm"], [-62.5, 0., 0.])
            self.assertEqual(later["relative_mm"]["milk_1"], [-110., 0., 0.])
            with h5py.File(self.raw, "r") as handle:
                for t in (0, 5, 10):
                    self.assertEqual(frames[t], tuple(_jpeg(handle["data/demo_0/" + cam][t])
                                                      for cam in ("image", "wrist_image")))
        self.raw.rename(self.raw.with_suffix(".unavailable"))
        with FrameReader(self.pref, self.page) as reader:
            self.assertEqual(reader.frames(first), frames)
            for window, expected in ((first, context), (second, later)):
                from_page = reader.start_context(window)
                for field in ("relative_mm", "gain_mm"):
                    self.assertEqual({k: expected[field][k] for k in from_page[field]}, from_page[field])
                for field in ("delta_mm", "initial_distance_mm"):
                    self.assertEqual(from_page[field], expected[field])
            self.assertEqual(reader.frames(second), {k - 5: v for k, v in frames.items()})

    def test_review_falls_back_to_first_complete_query_if_step_zero_absent(self):
        with h5py.File(self.raw, "r+") as handle:
            handle["data/demo_0/policy_queries/query_000000"].attrs["executed_steps"] = 4
        second, _ = self.build()
        self.assertEqual(second["window_start"], 5)
        with FrameReader(self.pref) as reader:
            self.assertEqual(reader.start_context(second)["initial_distance_mm"], 320.1562)
        with FrameReader(self.pref, self.page) as reader:
            self.assertEqual(reader.start_context(second)["initial_distance_mm"], 110.)

    def test_review_rejects_invalid_motion_or_initial_distance(self):
        first, _, _ = self.build()
        html = self.page.read_text(encoding="utf8")
        data = html.split('<script id="pick-data" type="application/json">', 1)[1].split("</script>", 1)[0]
        for field, value in (("distance_mm", 50.), ("path", [[0.] * 3] * 5), ("path", [[0.] * 3] * 6)):
            with self.subTest(field=field, value=value):
                payload = json.loads(data)
                row = next(x for x in payload["windows"] if x["id"] == first["window_id"])
                row[field] = value
                self.page.write_text(html.replace(data, json.dumps(payload), 1), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "distance|path|gain"), FrameReader(
                        self.pref, self.page) as reader:
                    reader.start_context(first)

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
