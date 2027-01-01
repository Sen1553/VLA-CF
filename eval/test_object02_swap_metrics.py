"""Paired Object02 geometry and direction tests, without LIBERO or JAX."""

from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval.object02_gradients import IDS, PROMPTS
from eval.object02_swap_metrics import report
from pick_scorer.common import read_json


def _case(swap):
    goals = np.array([[1., 0., 1.], [0., 1., 2.], [-1., 0., 3.]])
    if swap:
        goals[[0, 2], :2] = goals[[2, 0], :2]
    grad = np.repeat(goals[:, None, :2], 5, axis=1)
    # Full follows a fixed location that happens to be correct after the swap.
    fixed = grad if swap else grad[[2, 1, 0]]
    models = dict(full=dict(gradients=fixed.tolist()), aligned=dict(gradients=grad.tolist()))
    window = dict(init=0, step=0, models=models, actions=np.zeros((5, 7)).tolist(), goals=goals.tolist(),
                  start_eef=[1., 1., 0.], endpoint=[0., 0., 0.])
    return dict(init=0, group="group0", windows=[window, dict(deepcopy(window), step=15)], skipped=[])


class SwapMetricsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.plan = dict(models={"full": {}, "aligned": {}}, prompts=PROMPTS, object_ids=IDS,
                         starts=[0, 15], matrix=np.tile(np.eye(2), (1, 5)).tolist(), atol=1e-5)
        self.base, self.swap = _case(False), _case(True)

    def summarize(self):
        with redirect_stdout(io.StringIO()):
            result = report(self.folder, self.plan, [self.base], [self.swap])
        self.assertEqual(read_json(self.folder / "summary.json"), result)
        with (self.folder / "paired.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), result["windows"] * 6)
        return result

    def test_tracking_and_fixed_location(self):
        self.swap["windows"].reverse()
        result = self.summarize()["models"]
        for name in ("butter", "tomato_sauce"):
            fixed = result["full"]["overall"]["prompts"][name]
            tracked = result["aligned"]["overall"]["prompts"][name]
            self.assertAlmostEqual(fixed["pre_own_cos"], -1.)
            self.assertAlmostEqual(fixed["post_own_cos"], 1.)
            self.assertEqual(fixed["both_win_rate"], 0.)
            self.assertEqual(fixed["same_site_rate"], 1.)
            self.assertAlmostEqual(fixed["new_gain"], 0.)
            self.assertEqual(tracked["both_win_rate"], 1.)
            self.assertEqual(tracked["same_site_rate"], 0.)
            self.assertAlmostEqual(tracked["new_gain"], 2.)
            self.assertAlmostEqual(tracked["grad_cos"], tracked["reference_cos"])
        control = result["aligned"]["overall"]["prompts"]["cream_cheese"]
        self.assertIsNone(control["both_win_rate"])
        self.assertIsNone(control["new_gain"])
        self.assertAlmostEqual(control["grad_cos"], 1.)

    def test_zero_gradient_keeps_pair_denominator(self):
        self.swap["windows"][0]["models"]["aligned"]["gradients"][0] = [[0., 0.]] * 5
        result = self.summarize()["models"]["aligned"]
        row = result["overall"]["prompts"]["butter"]
        self.assertEqual(row["valid"], 1)
        self.assertEqual(row["zero_gradient"], 1)
        self.assertEqual(row["both_win_rate"], .5)
        self.assertIsNone(result["by_step"]["0"]["prompts"]["butter"]["pre_own_cos"])
        self.assertEqual(result["by_step"]["0"]["prompts"]["butter"]["both_win_rate"], 0.)

    def test_exclusions_must_be_documented(self):
        self.swap["windows"].pop()
        with self.assertRaisesRegex(ValueError, "explicitly skipped"):
            self.summarize()
        self.swap["skipped"].append(dict(step=15, reason="collision"))
        result = self.summarize()
        self.assertEqual(result["windows"], 1)
        self.assertEqual(result["skipped"], [dict(init=0, step=15, reason="collision", source="swap")])
        self.assertEqual(result["models"]["full"]["by_step"]["15"]["windows"], 0)

    def test_mismatched_actions_poses_or_groups(self):
        for key in ("actions", "goals", "start_eef", "endpoint"):
            self.swap = _case(True)
            a = np.asarray(self.swap["windows"][0][key])
            a.flat[0] += 1e-4
            self.swap["windows"][0][key] = a.tolist()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.summarize()
        self.swap = _case(True)
        self.swap["group"] = "different"
        with self.assertRaisesRegex(ValueError, "initial states"):
            self.summarize()
        self.swap = _case(False)
        with self.assertRaisesRegex(ValueError, "XY swap"):
            self.summarize()
        self.plan["prompts"] = PROMPTS[::-1]
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.summarize()


if __name__ == "__main__":
    unittest.main()
