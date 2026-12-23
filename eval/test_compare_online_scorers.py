"""A shared no-guidance baseline must be reproducible across Scorer servers."""

import json
from pathlib import Path
import tempfile
import unittest

from eval.collect_pick_data import guidance_query_key
from eval.compare_online_scorers import compare
from pick_scorer.common import file_sha256


class OnlineComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.full = self.root / "full"
        self.aligned = self.root / "aligned"
        self.save_run(self.full, ["wrong", "correct"])
        self.save_run(self.aligned, ["correct", "no_pick"])

    def save_run(self, directory, outcomes, *, seed=7, strength=5, control=0., prompt="pick bowl",
                 offset=0, broken_key=False):
        checkpoint = directory.with_suffix(".npz")
        checkpoint.write_bytes(directory.name.encode())
        settings = dict(scorer_sha256=file_sha256(checkpoint), guidance_stop="client_first_close_v1",
                        guidance_strength=strength, seed=7)
        reports = dict(settings=settings, requested=2, valid_pairs=2, directories={}, episodes={})
        for arm in ("baseline", "guided"):
            dest = directory / arm
            (dest / "trajectories").mkdir(parents=True, exist_ok=True)
            reports["directories"][arm] = str(dest)
            reports["episodes"][arm] = []
            args = dict(guidance_arm=arm, seed=seed, replan_steps=5, num_steps_wait=10, resize_size=224,
                        guidance_stop="first_close", use_custom_conditions=True, hide_grasped_object=True,
                        task_suite_name="libero_cf_spatial")
            config = dict(args=args, online_settings=settings, input_modality="vision_language",
                          evaluation_protocol="v1", server_metadata=dict(settings, training_config="pi05_libero"))
            (dest / "run_config.json").write_text(json.dumps(config))
            for i, outcome in enumerate(outcomes if arm == "guided" else ["wrong", "correct"]):
                group = f"scene/{i}"
                row = dict(arm=arm, task_id=9, init_state_id=i + offset, split_group_id=group, status="valid",
                           requested_object="b", picked_object={"correct": "b", "wrong": "a"}.get(outcome),
                           first_pick=outcome, following_success=outcome == "correct", stop_step=None)
                reports["episodes"][arm].append(row)
                q = dict(step=0, guidance_query_key=guidance_query_key(group, 0, 0) + int(broken_key),
                         guidance_enabled=arm == "guided")
                action = [control if arm == "baseline" else 0.2] + [0.] * 6
                traj = dict(sent_prompt=prompt, pick_guidance=dict(row, queries=[q]), steps=[dict(action=action)]*5)
                (dest / "trajectories" / f"{i}.json").write_text(json.dumps(traj))
        (directory / "guided" / "paired_guidance.json").write_text(json.dumps(reports))

    def compare(self):
        return compare(self.full, self.aligned, self.full.with_suffix(".npz"), self.aligned.with_suffix(".npz"))

    def test_three_arms_keep_wrong_and_failed_grasps_separate(self):
        result = self.compare()
        self.assertEqual(result["initial_states"], 2)
        self.assertEqual(result["arms"]["baseline"]["episodes"], 2)
        self.assertEqual(result["arms"]["aligned"]["no_pick"], 1)
        changes = result["comparisons"]["full_to_aligned"]
        self.assertEqual(changes["wrong_to_correct"], 1)
        self.assertEqual(changes["transitions"]["correct_to_no_pick"], 1)
        self.assertEqual(changes["pick_delta_pp"], 0.)

    def test_mismatches(self):
        for setting, expected in ((dict(seed=8), "settings"), (dict(strength=1), "settings"),
                                  (dict(control=.1), "baseline actions"), (dict(prompt="other"), "prompt"),
                                  (dict(offset=1), "initial states"), (dict(broken_key=True), "sampling key")):
            with self.subTest(setting=setting):
                self.save_run(self.aligned, ["correct", "wrong"], **setting)
                with self.assertRaisesRegex(ValueError, expected):
                    self.compare()

    def test_wrong_checkpoint(self):
        self.aligned.with_suffix(".npz").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.compare()
