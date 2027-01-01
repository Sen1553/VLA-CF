"""Offline layout review from small receipts and paired frame arrays."""

import base64
import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
from PIL import Image

from eval import layout_review as review


class LayoutReviewTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tasks = [f"libero_cf_ood/{i:02d}-pick_up_the_item.bddl" for i in range(1, 5)]
        self.cases = []
        self.alt = dict(targets=["a", "b"], prompts=["pick <a> & place", "pick b"],
                        original_bins=[0, 0], swapped_bins=[0, 0])
        self.data = dict(image=np.stack([np.full((8, 8, 3), k, np.uint8) for k in (16, 32)]),
                         wrist_image=np.stack([np.full((8, 8, 3), k, np.uint8) for k in (48, 64)]),
                         object_names=np.array(["b", "a"]),
                         goals=np.array([[[2., 3., 0.], [2., 1., 0.]], [[3., 2., 0.], [3., 4., 0.]]]),
                         endpoint=np.array([[2., 2., 0.], [3., 3., 0.]]))

    def add(self, wid, task=0, status="complete", reasons=(), initial="init0"):
        row = dict(task_key=self.tasks[task], window_id=wid, window_start=5, split_group_id=initial)
        rec = dict(status=status, reasons=list(reasons)) if status else None
        if status == "complete":
            filename = f"pair_{len(self.cases)}.npz"
            diag = dict(visible_pixels={"a": 20, "b": 25}, max_motion_m=.002, max_eef_error_m=.00001)
            rec.update(alternative=self.alt, frame=filename, diagnostics=dict(original=diag, swap=diag))
            np.savez(self.root / filename, **self.data)
        self.cases.append((row, rec))

    def run_review(self, count=6):
        summary = dict(eligible=17, tasks={task: dict(eligible=i, rejected={}) for i, task in enumerate(self.tasks)},
                       bin_centers_deg=list(range(0, 360, 45)),
                       train_direction_histogram={"a": [0, 0, 0, 0, 0, 0, 10, 0], "b": [1] * 8},
                       proposed_direction_histogram={"a": [1] * 8})
        plan = dict(mode="pilot", summary=summary, rows=[row for row, _ in self.cases])
        with contextlib.redirect_stdout(io.StringIO()):
            result = review.report(self.root, plan, self.cases, preview_per_task=count)
        self.assertEqual(json.loads((self.root / "summary.json").read_text(encoding="utf-8")), result)
        return result, (self.root / "review.html").read_text(encoding="utf-8")

    def test_fallback_and_direction_counts_use_measured_replay(self):
        self.add("w<script>", reasons=("unstable",))
        self.add("skipped", 1, "skipped", ("unstable", "<script>"))
        self.add("pending", 2, None)
        result, html = self.run_review()
        self.assertEqual([result[k] for k in ("planned", "complete", "skipped", "pending")], [3, 1, 1, 1])
        self.assertEqual(result["acceptance_rate"], .5)
        self.assertEqual(result["accepted_after_retry"], 1)
        self.assertEqual(result["failed_alternatives"], {"unstable": 2, "<script>": 1})
        self.assertEqual(result["tasks"][self.tasks[1]]["skipped"], 1)
        self.assertEqual(result["tasks"][self.tasks[3]]["planned"], 0)
        self.assertEqual(result["direction_count"], 2)
        self.assertEqual(result["changed_directions"], 2)
        self.assertEqual(result["original_direction_histogram"]["a"][6], 1)
        self.assertEqual(result["accepted_direction_histogram"]["a"][2], 1)
        self.assertEqual(result["direction_stats"]["a"]["new_bins"], [2])
        self.assertEqual(result["direction_stats"]["a"]["accepted_positive_y"], 1)
        self.assertEqual(result["new_target_bins"], 1)
        self.assertEqual(result["median_angle_deg"], 180.)
        self.assertNotIn("<script>", html)
        self.assertIn("pick &lt;a&gt; &amp; place", html)
        self.assertIn("w&lt;script&gt;", html)
        images = re.findall('src="data:image/jpeg;base64,([^"]+)"', html)
        first_pixels = [Image.open(io.BytesIO(base64.b64decode(s))).getpixel((0, 0))[0] for s in images]
        self.assertEqual(first_pixels, [16, 32, 48, 64])

    def test_preview_cap_preserves_counts_and_favors_different_resets(self):
        self.add("first-window")
        self.add("repeated-window")
        self.cases[-1][1]["diagnostics"]["swap"]["visible_pixels"]["b"] = 17
        self.add("other-reset", initial="init1")
        result, html = self.run_review(count=2)
        self.assertIn("first-window", html)
        self.assertIn("other-reset", html)
        self.assertNotIn("repeated-window", html)
        self.assertEqual(result["initial_states"], 2)
        self.assertEqual(result["direction_count"], 6)
        self.assertEqual(result["quality"]["min_visible_pixels"], 17)
        stats, html = self.run_review(count=0)
        self.assertNotIn("data:image", html)
        self.assertEqual(stats, dict(result, preview_per_task=0))

    def test_empty_coverage_and_invalid_inputs(self):
        self.add("pending", status=None)
        result, html = self.run_review()
        self.assertIsNone(result["acceptance_rate"])
        self.assertIsNone(result["median_angle_deg"])
        self.assertNotIn("data:image", html)
        with self.assertRaises(ValueError):
            self.run_review(-1)
        self.add("bad")
        self.cases[-1][1]["frame"] = "../outside.npz"
        with self.assertRaisesRegex(ValueError, "path"):
            self.run_review()

    def test_angular_wrap_and_undefined_directions(self):
        goals = self.data["goals"]
        goals[:, 1, :] = self.data["endpoint"] + np.array([[-1., .01, 0.], [-1., -.01, 0.]])
        angles = review._angles(self.data, ["a", "b"])
        self.assertAlmostEqual(angles[0][2], 2 * np.degrees(np.arctan(.01)))
        goals[0, 1] = self.data["endpoint"][0]
        with self.assertRaisesRegex(ValueError, "Undefined"):
            review._angles(self.data, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
