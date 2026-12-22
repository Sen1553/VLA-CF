"""Replay the inverse-direction experiment with a known nonlinear simulator."""

import contextlib
import io
import json
import unittest

import numpy as np

from eval import test_estimate_pick_jacobian as calibration


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class DirectionReplayTest(unittest.TestCase):
    def calibrate(self, suites=("object",)):
        # Reuse the synthetic HDF5, preference builder and forward calibration.
        self.fixture = calibration.JacobianReplayTest()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.fixture.plan(suites=suites)
        self.fixture.cli("replay", "--split", "train")
        self.fixture.check_fit()
        self.fixture.envs.clear()
        self.fixture.restored.clear()
        self.output = self.fixture.root / "directions"

    def cli(self, command, *args):
        from eval.validate_pick_jacobian_directions import main

        with contextlib.redirect_stdout(io.StringIO()):
            return main([command, "--work-dir", str(self.fixture.work),
                         "--output-dir", str(self.output), *args], env_factory=self.fixture.factory)

    def test_three_suites_on_validation_only_and_resume(self):
        suites = ("object", "ood", "spatial")
        self.calibrate(suites)
        self.cli("replay", "--validate-only")
        self.assertFalse(self.fixture.envs)
        self.assertFalse((self.output / "run.json").exists())
        self.cli("replay", "--suite", "ood", "--limit", "1")
        self.assertEqual(len(self.fixture.restored), 10)
        paths = list((self.output / "cases").rglob("*.json"))
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].parent.name, "ood")
        with self.assertRaisesRegex(ValueError, "pending"):
            self.cli("summarize")
        self.assertFalse((self.output / "summary.json").exists())

        self.cli("replay")
        self.cli("replay")  # All windows should now be cached.
        self.assertEqual(len(self.fixture.restored), 90)
        self.fixture.check_split("validation")
        self.cli("summarize")
        report = read(self.output / "summary.json")
        self.assertEqual(set(report["by_suite"]), set(suites))
        self.assertEqual(report["overall"]["both_goals"]["full"]["wins"], 9)
        self.assertEqual(report["overall"]["both_goals"]["random"]["wins"], 0)
        for suite in suites:
            self.assertEqual(report["coverage"][suite]["complete"], 3)
        windows = read(self.fixture.work / "plan.json")["windows"]
        expected = {w["window_id"]: w for w in windows if w["split"] == "validation"}
        cases = [read(p) for p in (self.output / "cases").rglob("*.json")]
        self.assertEqual({c["window_id"] for c in cases}, set(expected))
        for side in ("matched", "alternate"):
            gains = []
            for case in cases:
                scores = case["scores"][side]
                self.assertEqual(set(scores), {"full", "weighted", "uniform", "random", "reverse"})
                # The goals lie on opposite X sides. Compute the analytical
                # nonlinear response to detect scripts scoring only J @ delta.
                row = expected[case["window_id"]]
                episode = int(row["trajectory_id"].split("_")[1])
                end_x = self.fixture.records[episode][0][row["window_start"] + 5, 0]
                goal = row["target_object_id" if side == "matched" else "distractor_object_id"]
                dx = 1000 * ({"milk_1": 0., "ketchup_1": .4}[goal] - end_x)
                # Sum of squared step weights is 55; squared X-response norm is 17.
                delta = np.sign(dx) * .05 * np.sqrt(55 / 17) * np.array([4., 1.])
                shift = calibration.ProbeEnv.response[:2, :2] @ delta + delta ** 2
                full = scores["full"]
                self.assertAlmostEqual(full["gain_mm"], abs(dx) - np.hypot(dx - shift[0], shift[1]))
                self.assertGreater(full["relative_gain_mm"], 0.)
                self.assertGreater(full["vs_swapped_mm"], 0.)
                self.assertGreater(full["cosine"], .99)
                self.assertLess(scores["reverse"]["gain_mm"], 0.)
                self.assertAlmostEqual(scores["random"]["vs_swapped_mm"], 0.)
                gains.append(full["gain_mm"])
            self.assertAlmostEqual(report["overall"][side]["full"]["mean_gain_mm"], np.mean(gains))

    def test_failed_window_requires_explicit_retry(self):
        self.calibrate()
        self.fixture.force_mismatch = True
        self.cli("replay", "--limit", "1")
        case = next((self.output / "cases" / "object").glob("*.json"))
        self.assertEqual(read(case)["status"], "skipped")
        self.fixture.force_mismatch = False
        self.cli("replay")
        self.assertEqual(read(case)["status"], "skipped")
        self.fixture.restored.clear()
        self.cli("replay", "--retry-skipped")
        self.assertEqual(read(case)["status"], "complete")
        self.assertEqual(len(self.fixture.restored), 10)

    def test_refuse_different_run_or_changed_model_before_replay(self):
        self.calibrate()
        self.cli("replay", "--step-norm", "0.05", "--seed", "7", "--limit", "1")
        self.fixture.envs.clear()
        for flag, value in (("--step-norm", "0.1"), ("--seed", "8")):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "Different run settings"):
                self.cli("replay", flag, value)
        pairs = self.fixture.pref / "pairs.jsonl"
        original = pairs.read_bytes()
        pairs.write_bytes(original + b"\n")
        with self.assertRaises(ValueError):
            self.cli("replay")
        pairs.write_bytes(original)
        with (self.fixture.work / "jacobian.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.cli("replay")
        self.assertFalse(self.fixture.envs)


if __name__ == "__main__":
    unittest.main()
