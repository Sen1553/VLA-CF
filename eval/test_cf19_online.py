"""Check scheduling, receipts and the locked holdout without a live GPU."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval import cf19_online as run
from eval import online_pick_guidance as online
from eval.test_online_pick_guidance import metadata


class CF19OnlineTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plan = dict(schema=run.PROCEDURE, tasks=run.catalog(), seed=7,
                         models={m: dict(sha=m, path=m + ".npz") for m in run.MODELS},
                         choices=[[1., 0], [1., 30], [3., 0], [3., 30]], batch_size=5,
                         preferences_dir="preferences")
        run.write_json(self.root / "plan.json", self.plan)

    def test_splits_pilot_and_control(self):
        self.assertEqual(run._plan(self.root), self.plan)
        pilot = list(run.schedule(self.plan, "dev", self.plan["choices"], True))
        self.assertEqual([j["arm"] for j in pilot], ["baseline", "full_s1_h0", "aligned_s1_h0"])
        self.assertEqual({j["task"] for j in pilot}, {"object02"})
        dev = list(run.schedule(self.plan, "dev", self.plan["choices"]))
        test = list(run.schedule(self.plan, "test", [[3., 30]]))
        for schedule, count, tasks in ((dev, 2250, 5), (test, 2400, 16)):
            self.assertEqual(sum(j["count"] for j in schedule), count)
            self.assertEqual(len({(j["task"], j["arm"], j["start"]) for j in schedule}), len(schedule))
            self.assertEqual(sum(j["count"] for j in schedule if j["arm"] == "baseline"), tasks * 50)
            self.assertTrue(all(j["cap"] == 0 for j in schedule if j["arm"] == "baseline"))
        self.assertTrue(all(j in dev for j in pilot))
        self.assertFalse({j["task"] for j in dev} & {j["task"] for j in test})
        with contextlib.redirect_stdout(io.StringIO()) as output:
            run.main(["run", "--split", "dev", "--work-dir", str(self.root), "--dry-run", "--pilot"])
        self.assertIn("new episodes 15", output.getvalue())
        self.assertIn("--args.guidance_arm baseline", output.getvalue())

    def test_common_setting_and_test_lock(self):
        with self.assertRaisesRegex(ValueError, "Run select"):
            run.test_choices(self.root, self.plan)
        with self.assertRaisesRegex(ValueError, "Incomplete dev"):
            run.finish(self.root, "dev")
        rates = {run.arm_name(m,s,h):dict(pick=.2, success=.1, no_pick=0)
                 for m in run.MODELS for s,h in self.plan["choices"]}
        summary = dict(overall=rates)
        self.assertEqual(run.choose(summary, self.plan["choices"]), [1., 30])
        rates["full_s3_h0"]["pick"] = .5
        rates["aligned_s1_h30"]["pick"] = .4
        (self.root / "dev").mkdir()
        run.write_json(self.root / "dev/summary.json", summary)
        path = self.root / "selection.json"
        run.write_json(path, run.selection(self.plan, summary))
        self.assertEqual(run.test_choices(self.root, self.plan), [[3., 0]])
        run.write_json(path, dict(run.read_json(path), cap=30))
        with self.assertRaisesRegex(ValueError, "locked selection"):
            run.test_choices(self.root, self.plan)

    def make_batch(self, job, pixel=0):
        spec = self.plan["tasks"][job["task"]]
        mode = "baseline" if job["arm"] == "baseline" else "guided"
        directory = self.root / job["arm"]
        (directory / "trajectories").mkdir(parents=True, exist_ok=True)
        args = dict(task_suite_name=spec["suite"], starting_task_id=spec["tid"], num_tasks=1,
                    init_state_start=0, num_trials_per_task=job["count"], replan_steps=5,
                    guidance_arm=mode, guidance_stop="first_close", guidance_max_steps=job["cap"],
                    seed=7, num_steps_wait=10, resize_size=224, use_custom_conditions=True)
        server = dict(metadata(), training_config="pi05_libero", guidance_strength=job["strength"],
                      scorer_sha256=job["model"])
        run.write_json(directory / "run_config.json",
                       dict(args=args, server_metadata=server, evaluation_protocol=run.PROTOCOL,
                            input_modality="vision_language"))
        for i in range(job["count"]):
            episode = online.OnlineEpisode(mode, spec["spec"], [i], guidance_stop="first_close",
                                           guidance_max_steps=job["cap"])
            obs = dict(agentview_image=np.array([pixel]), robot0_eye_in_hand_image=np.array([0]),
                       robot0_eef_pos=[0,0,1], robot0_eef_quat=[1,0,0,0], robot0_gripper_qpos=[0,0])
            with patch.object(online, "FirstPickMetric") as metric:
                metric.return_value.step = metric.return_value.picked = None
                metric.return_value.outcome = "no_pick"
                episode.begin(None, obs)
                episode.request(0)
                for t in range(5):
                    episode.after_action(t, obs, -1., [])
                traj = dict(status="valid", sent_prompt=spec["prompt"],
                            following=dict(condition=spec["spec"]["following_condition"], success=False, touched=False),
                            steps=[{"action": [0]*6+[-1]}]*5)
                traj["pick_guidance"] = dict(episode.result(spec["tid"], i, traj), queries=episode.queries)
                run.write_json(directory / "trajectories" / f"{i}.json", traj)
        return directory

    def test_resume_and_detect_unpaired_or_modified_logs(self):
        base, full, aligned = list(run.schedule(self.plan, "dev", self.plan["choices"], True))
        for j in (base, full, aligned):
            run.record_batch(self.root, "dev", self.plan, j, self.make_batch(j))
            self.assertEqual(len(run.read_batch(self.root, "dev", self.plan, j, True)), 5)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            run.main(["run", "--work-dir", str(self.root), "--split", "dev", "--pilot"])
        self.assertIn("pending 0", output.getvalue())
        changed = self.make_batch(aligned, pixel=255)
        with self.assertRaisesRegex(ValueError, "observation"):
            run.record_batch(self.root, "dev", self.plan, aligned, changed)
        with self.assertRaisesRegex(ValueError, "differs"):
            run.read_batch(self.root, "dev", self.plan, aligned, True)
        path = run._receipt(self.root, "dev", full)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["rows"][0]["pick"] = "correct"
        run.write_json(path, data)
        with self.assertRaisesRegex(ValueError, "damaged"):
            run.read_batch(self.root, "dev", self.plan, full)


if __name__ == "__main__":
    unittest.main()
