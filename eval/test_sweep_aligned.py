"""Exercise MT6 pairing and resumption without a policy server or renderer."""

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval import sweep_aligned as sweep
from eval.collect_pick_data import guidance_query_key
from eval.compare_online_scorers import _protocol
from pick_scorer.common import file_sha256, read_json, write_json


class SweepTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        self.root = Path("mt6_v1")
        self.ckpt = Path("aligned.npz")
        self.ckpt.write_bytes(b"aligned")
        self.config = dict(protocol="v1", modality="vision_language", policy="pi05_libero", seed=7,
                           replan_steps=5, num_steps_wait=10, resize_size=224, guidance_stop="first_close",
                           use_custom_conditions=True, hide_grasped_object=True)
        settings = dict(guidance_axes="xy", guidance_normalization="unit", guidance_strength=5,
                        guidance_max_time=.5, guidance_stop="client_first_close_v1", seed=7,
                        scorer_sha256=file_sha256(self.ckpt), sampling_num_steps=10, scorer_state_mode="none")
        episodes = []
        for i in range(25, 30):
            b, g = (self.traj(i, arm, 0) for arm in ("baseline", "guided"))
            episodes.append(dict(suite="libero_cf_object", task_id=8, init_state_id=i, target="soup",
                                 baseline="wrong", baseline_object="pudding", baseline_success=False,
                                 full="wrong", full_object="pudding", full_success=False, full_first5_xy_l2=.4,
                                 aligned="wrong", aligned_object="pudding", aligned_success=False,
                                 aligned_first5_xy_l2=5**.5, protocol=_protocol(b, g)))
        path = self.root / "object09" / "online.json"
        path.parent.mkdir(parents=True)
        write_json(path, dict(schema="pick_online_scorers_v1", settings=dict(aligned=settings),
                              config=self.config, episodes=episodes))
        self.refs = sweep.references(self.root, self.ckpt, ["object09"])
        self.ref = self.refs["object09"]

    def traj(self, i, arm, limit):
        group = f"scene/{i}"
        guided = arm == "guided"
        count = (limit or 35) if guided else 0
        queries = [dict(step=j, guidance_query_key=guidance_query_key(group, 0, j), guidance_enabled=j < count)
                   for j in range(0, 35, 5)]
        log = dict(arm=arm, split_group_id=group, init_state_id=i, task_id=8, requested_object="soup",
                   status="valid", first_pick="correct" if guided else "wrong", following_success=guided,
                   picked_object="soup" if guided else "pudding", stop_step=None, queries=queries,
                   guidance_max_steps=limit, guided_steps=count,
                   guidance_end_reason=("max_steps" if limit else "episode_end") if guided else "baseline")
        steps = [dict(action=[float(j < count)] + [0.] * 6) for j in range(35)]
        return log, "pick soup", steps

    def fake_run(self, cmd, check):
        def arg(key):
            return cmd[cmd.index("--args." + key) + 1]
        self.assertTrue(check)
        self.assertEqual(arg("starting_task_id"), "8")
        self.assertEqual(arg("init_state_start"), "25")
        self.assertEqual(arg("expected_scorer_sha256"), file_sha256(self.ckpt))
        cap = int(arg("guidance_max_steps"))
        settings = sweep.setting(self.ref, float(arg("expected_guidance_strength")), cap)
        directory = sweep._directory(arg("model_name"), settings)
        report = dict(settings=settings, requested=5, valid_pairs=5, directories={}, episodes={})
        for arm in ("baseline", "guided"):
            run = directory / arm
            (run / "trajectories").mkdir(parents=True)
            report["directories"][arm] = str(run)
            report["episodes"][arm] = []
            args = dict(self.config, task_suite_name="libero_cf_object", guidance_arm=arm, guidance_max_steps=cap)
            write_json(run / "run_config.json", dict(args=args, evaluation_protocol="v1", online_settings=settings,
                       input_modality="vision_language", server_metadata=dict(settings, training_config="pi05_libero")))
            for i in range(25, 30):
                log, prompt, steps = self.traj(i, arm, cap)
                write_json(run / "trajectories" / f"{i}.json", dict(pick_guidance=log, sent_prompt=prompt, steps=steps))
                report["episodes"][arm].append({k: v for k, v in log.items() if k != "queries"})
        write_json(directory / "guided" / "paired_guidance.json", report)

    def launch(self, strength, cap):
        sweep.run_task(self.root, "object09", self.ref, self.ckpt, strength, cap, False)

    def test_sweep_reuses_verified_tasks_and_compares_against_both_controls(self):
        with patch.object(sweep.subprocess, "run", side_effect=self.fake_run) as run, contextlib.redirect_stdout(io.StringIO()):
            self.launch(5, 0)
            for _ in range(2):
                self.launch(5, 20)
                self.launch(2, 0)
            self.assertEqual(run.call_count, 2)
            sweep.summarize(self.root, self.refs, self.ckpt)
        out = self.root / "aligned_sweep"
        stats = {x["setting"]: x for x in read_json(out / "summary.json")["summary"] if x["task"] == "all"}
        self.assertEqual(stats["aligned_s5_h20"]["cap_hits"], 5)
        self.assertEqual(stats["aligned_s5_h20"]["wins_vs_s5"], 5)
        self.assertEqual(stats["aligned_s2"]["wins_vs_baseline"], 5)
        self.assertEqual(stats["aligned_s2"]["steps_median"], 35)
        self.assertTrue((out / "episodes.csv").is_file())

    def test_reject_changed_baseline_and_first_chunk(self):
        with patch.object(sweep.subprocess, "run", side_effect=self.fake_run), contextlib.redirect_stdout(io.StringIO()):
            self.launch(5, 30)
            row = self.ref["episodes"][0]
            row["aligned_first5_xy_l2"] = 0.
            with self.assertRaisesRegex(ValueError, "first XY"):
                self.launch(5, 30)
            row["protocol"]["baseline_actions_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "baseline actions"):
                self.launch(5, 30)
        for strength, cap in ((-1, 0), (0, 0), (1, 3), (float("nan"), 5)):
            with self.assertRaises(ValueError):
                sweep.setting(self.ref, strength, cap)


if __name__ == "__main__":
    unittest.main()
