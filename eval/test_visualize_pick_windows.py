"""Portable pick-window reports built from temporary HDF5 and preference indices."""

import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest

import h5py
import numpy as np
from PIL import Image

from eval import visualize_pick_windows as view
from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_action_windows import build_window_index
from eval.pick_window_labels import DirectionalConfig
from eval.test_build_pick_preferences import write_source


class WindowReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "抓取 核查"
        root.mkdir()
        self.raw = root / "采集 数据.hdf5"
        self.pref = root / "窗口 索引"
        self.out = root / "核查 报告.html"
        write_source(self.raw)
        with h5py.File(self.raw, "r+") as handle:
            # Put the first two accepted starts exactly on the 20 and 10 cm boundaries.
            g = handle["data/demo_0"]
            for t, x in [(0, .2), (5, .1)]:
                g["obs/ee_pos"][t] = [x, 0., 0.]
                g["state"][t, :3] = [x, 0., 0.]

    def report(self, endpoints_only=False, **options):
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.raw, output_dir=self.pref, **options))
            inputs = [self.raw, *self.pref.iterdir()]
            before = [hashlib.sha256(p.read_bytes()).digest() for p in inputs]
            summary = view.build_report(self.pref, self.out, endpoints_only=endpoints_only)
        self.assertEqual(before, [hashlib.sha256(p.read_bytes()).digest() for p in inputs])
        html = self.out.read_text(encoding="utf-8")
        payload = json.loads(html.split('<script id="pick-data" type="application/json">', 1)[1]
                             .split("</script>", 1)[0])
        self.assertEqual(payload["summary"], summary)
        frame = re.search(r"data:image/jpeg;base64,([a-zA-Z0-9+/=]+)", html)
        self.assertIsNotNone(frame)
        self.assertTrue(base64.b64decode(frame.group(1), validate=True).startswith(b"\xff\xd8"))
        return summary, payload["windows"]

    def test_start_based_bins_include_only_labels_but_skipped_windows_remain_inspectable(self):
        summary, windows = self.report(directional=DirectionalConfig(version="v1"))
        self.assertEqual(len(windows), 60)
        self.assertEqual([summary[k] for k in ("candidates", "labeled", "selected", "paired")],
                         [60, 30, 30, 30])
        self.assertEqual(summary["thirds"], [10, 20, 0])
        self.assertEqual(summary["strengths"], {"strong": 30})
        self.assertEqual(summary["candidate_thirds"], [20, 20, 20])
        self.assertEqual(summary["first_query_candidates"], 20)
        self.assertEqual(summary["first_query_labeled"], 10)
        self.assertEqual(summary["distances"], [1, 20, 9])
        demo = sorted((w for w in windows if w["demo"] == "demo_0"), key=lambda w: w["start"])
        self.assertEqual([(w["start"], w["end"], w["first"], w["third"]) for w in demo],
                         [(0, 5, 13, 0), (5, 10, 13, 1), (10, 15, 13, 2)])
        self.assertEqual([w["distance_mm"] for w in demo[:2]], [200, 100])
        self.assertEqual([w["first_close"] for w in demo], [13, 13, 13])
        self.assertEqual([w["close_bin"] for w in demo], [1, 0, None])
        self.assertEqual(demo[0]["label"], "milk_1")
        self.assertTrue(all(not w["mismatch"] for w in windows))
        self.assertAlmostEqual(demo[0]["metrics"][0], 100)
        self.assertEqual(demo[0]["path"][-1], [-100, 0, 0])
        self.assertEqual(demo[2]["target"], "milk_1")
        self.assertIsNone(demo[2]["label"])
        self.assertEqual(demo[2]["reason"], "grasp_or_pick_window")

    def test_weak_trend_evidence_stays_separate_from_current_window(self):
        record = build_window_index(self.raw)[0][1]
        approach = {"local_reason": "ambiguous_motion", "future_steps": 2,
                    "turn_m": .003, "future_progress_m": .025, "reason": ""}
        record.update(source_id="source", window_id="w", split="train", paired=True,
                      label_source=view.DIRECTIONAL_VERSION, label_status="auto_labeled",
                      label_confidence="approach_trend", window_target_object="milk_1",
                      label_weight=.5, evidence={"approach": approach})
        with h5py.File(self.raw, "r") as handle:
            g = handle["data/demo_0"]
            w, = view._read_episode(g, [record], 0)
            self.assertEqual((w["strength"], w["weight"]), ("weak", .5))
            self.assertFalse(w["mismatch"])
            self.assertEqual(w["approach"], approach)
            self.assertEqual(len(w["path"]), 6)
            self.assertEqual(len(w["future_path"]), 3)
            self.assertEqual(w["future_path"][0], w["path"][-1])
            np.testing.assert_allclose(w["future_path"][-1], 1000 * (g["obs/ee_pos"][12] - g["obs/ee_pos"][5]))
            self.assertEqual(view._summarize([w])["strengths"], {"weak": 1})
            approach["future_progress_m"] = .03
            changed, = view._read_episode(g, [record], 0)
            self.assertTrue(changed["mismatch"])
            approach["future_steps"] = 6
            with self.assertRaisesRegex(ValueError, "invalid future horizon"):
                list(view._read_episode(g, [record], 0))

    def test_legacy_grasp_weight_is_not_approach_confidence(self):
        summary, windows = self.report(label_mode="legacy")
        self.assertGreater(summary["labeled"], 0)
        self.assertEqual(summary["strengths"], {"legacy": summary["labeled"]})
        self.assertFalse(any(w["future_path"] for w in windows))

    def test_shared_frames_are_deduplicated_and_aligned_for_both_cameras(self):
        self.report()
        html = self.out.read_text(encoding="utf-8")
        frames = json.loads(html.split('id="frames-0">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(sorted(map(int, frames)), list(range(16)))
        with h5py.File(self.raw, "r") as handle:
            for t in (0, 4, 5, 15):
                for camera, url in zip(("image", "wrist_image"), frames[str(t)]):
                    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                        np.testing.assert_array_equal(image, handle["data/demo_0/" + camera][t])

    def test_summary_does_not_encode_images_or_change_inputs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.raw, output_dir=self.pref))
        self.assertEqual(view.build_report(self.pref, None)["labeled"], 30)
        self.assertFalse(self.out.exists())
        with h5py.File(self.raw, "r+") as handle:
            handle["data/demo_0/image"][0] = 255
        with self.assertRaises(ValueError):
            view.build_report(self.pref, self.out)
        self.assertFalse(self.out.exists())

    def test_high_cross_threshold_keeps_swaps_and_existing_output_is_preserved(self):
        summary, windows = self.report(endpoints_only=True, max_windows_per_trajectory_phase=1,
                                       min_train_trajectories=99, directional=DirectionalConfig(version="v1"))
        self.assertEqual([summary[k] for k in ("labeled", "selected", "paired")], [30, 20, 20])
        self.assertEqual(sum(w["selected"] for w in windows), 20)
        self.assertTrue(all(w["paired"] == w["selected"] for w in windows))
        previous = self.out.read_bytes()
        frames = json.loads(previous.decode("utf-8").split('id="frames-0">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(sorted(map(int, frames)), [0, 5, 10, 15])
        with self.assertRaises(FileExistsError):
            view.build_report(self.pref, self.out)
        self.assertEqual(self.out.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
