"""Small paired reports from multiple suites, without loading π0.5 or LIBERO."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from eval.summarize_online_guidance import check_first_close, closing_dy_mm, load_pairs, summarize


class ClosingTest(unittest.TestCase):
    def test_close_motion_skips_short_attempts_and_uses_pose_before_command(self):
        steps = [dict(action=[0.] * 6 + [cmd], eef_pos=[0., i*.003, 0.])
                 for i, cmd in enumerate([-1, 1, 1, 0] + [1]*10)]
        self.assertAlmostEqual(closing_dy_mm(steps), 30.)
        self.assertIsNone(closing_dy_mm(steps[:-1]))
        self.assertIsNone(closing_dy_mm(steps[-10:]))

    def test_stop_verification_covers_no_close_final_step_and_stale_actions(self):
        steps = [dict(action=[0.] * 6 + [cmd]) for cmd in [-1, 1, -1]]
        log = dict(arm="guided", stop_step=None, queries=[dict(step=0, guidance_enabled=True)])
        check_first_close(log, steps[:1])
        with self.assertRaisesRegex(ValueError, "Stop step"):
            check_first_close(log, steps)
        log["stop_step"] = 1
        check_first_close(log, steps[:2])
        with self.assertRaisesRegex(ValueError, "replan"):
            check_first_close(log, steps)
        log["queries"].append(dict(step=2, guidance_enabled=True))
        with self.assertRaisesRegex(ValueError, "flag"):
            check_first_close(log, steps)
        log["queries"][-1]["guidance_enabled"] = False
        check_first_close(log, steps)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write_pair(self, label, suite, outcomes, delta=0., strength=.1, key=7):
        report = dict(settings=dict(guidance_strength=strength), directories={}, episodes={},
                      requested=2, valid_pairs=1)
        for i, arm in enumerate(("baseline", "guided")):
            directory = self.root / (label + arm)
            (directory / "trajectories").mkdir(parents=True)
            report["directories"][arm] = "rollouts/experiment/" + directory.name
            (directory / "run_config.json").write_text(json.dumps({"args": {"task_suite_name": suite}}))
            row = dict(arm=arm, task_id=0, init_state_id=22, split_group_id="scene/abc",
                       requested_object="a", status="valid", first_pick=outcomes[i],
                       picked_object="a" if outcomes[i] == "correct" else None, following_success=False)
            report["episodes"][arm] = [row, dict(row, init_state_id=23, status="invalid_initial")]
            q = dict(step=0, guidance_query_key=key if i else 7, guidance_enabled=bool(i))
            traj = dict(pick_guidance=dict(row, queries=[q]), sent_prompt="pick a",
                        steps=[dict(action=[i * delta, 0., 0., 0., 0., 0., 1.])] * 5)
            (directory / "trajectories" / "episode.json").write_text(json.dumps(traj))
        path = directory / "paired_guidance.json"
        path.write_text(json.dumps(report))
        return path

    def test_joint_denominator_and_changed_motion_on_tied_outcomes(self):
        self.write_pair("one", "libero_cf_object", ("wrong", "correct"))
        self.write_pair("two", "libero_cf_spatial", ("no_pick", "no_pick"), delta=.1)
        rows, excluded, _ = load_pairs([self.root])
        self.assertEqual((len(rows), excluded), (2, 2))
        result = summarize(rows)
        self.assertEqual((result["pick"], result["wrong_to_correct"]), ((0., .5), 1))
        self.assertEqual((result["xy_changed"], result["xy_count"]), (1, 2))
        self.assertAlmostEqual(result["xy_median"], .1 * 5**.5 / 2)

    def test_reject_duplicate_incompatible_settings_and_noise(self):
        original = self.write_pair("a", "libero_cf_object", ("wrong", "wrong"))
        for label, kwargs, message in (("b", {}, "Repeated"), ("c", dict(strength=.2), "settings"),
                                       ("d", dict(key=6), "noise")):
            second = self.write_pair(label, "libero_cf_object", ("wrong", "wrong"), **kwargs)
            with self.assertRaisesRegex(ValueError, message):
                load_pairs([second] if label == "d" else [original, second])


if __name__ == "__main__":
    unittest.main()
