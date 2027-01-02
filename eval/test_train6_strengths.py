"""Train6 S5/S7 scheduling and recovery with checked synthetic rollout logs."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from eval import cf19_online as cf, online_pick_guidance as online, train6_strengths as run
from eval.test_online_pick_guidance import metadata


STARTS = {"ood11": 0, "spatial02": 12, "spatial05": 4}
MODELS = {"aligned": 29, "C_last": 16}


class StrengthsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("params", "assets"):
            (self.root / name).mkdir()
        self.dest = self.root / "train6_strengths_xy_v1"
        self.args = ["--work-dir", str(self.root), "--pi", str(self.root), "--policy-python", __file__]
        specs = cf.catalog()
        models = {m: dict(path=m + ".npz", sha=m[0].lower()*64, epoch=epoch) for m, epoch in MODELS.items()}
        self.plan = dict(seed=7, preferences_dir="prefs", models=models, groups={},
                         tasks={t: specs[t] for t in STARTS})
        self.controls = []
        for task, start in STARTS.items():
            spec = specs[task]
            groups = self.plan["groups"][task] = {}
            for i in range(start, start + 5):
                group = online.OnlineEpisode("guided", spec["spec"], [i]).group
                groups[str(i)] = group
                for arm in ("baseline", "aligned_s3_h0", "C_last_s3_h0",
                            "oracle_s3_h0", "oracle_s5_h0", "oracle_s7_h0"):
                    self.controls.append(dict(arm=arm, task=task, init=i, scene=spec["scene"], group=group,
                        observation="obs", key=online.picks.guidance_query_key(group, 0, 0), prompt=spec["prompt"],
                        target=spec["target"], status="valid", pick="wrong", success=False, touch=False,
                        guided_steps=0, first_xy=[[0., 0.]]*5, picked="other", directory="old"))

    def test_schedule_and_server_isolation(self):
        jobs = list(run.schedule((5, 7)))
        self.assertEqual(len(jobs), 12)
        self.assertEqual({(j["task"], j["start"], j["model"], j["strength"]) for j in jobs},
                         {(t, start, m, s) for t, start in STARTS.items() for m in MODELS for s in (5, 7)})
        for j in jobs:
            self.assertEqual((j["count"], j["cap"], j["arm"]), (5, 0, cf.arm_name(j["model"], j["strength"], 0)))
            server = cf.server_args("py", "pi", self.plan, j, 8019)
            self.assertIn("pick_scorer.serve_guided", server)
            self.assertEqual(server[server.index("--axes")+1], "xy")
            self.assertNotIn("--args.oracle_plan", cf.client_args(self.plan, j, 8019, "test"))

    def test_only_matched_historical_controls(self):
        s3 = self.root / "train6_s3_h0_seed7"
        ref = self.root / "train6_oracle_xy_v1"
        s3.mkdir()
        ref.mkdir()
        cf.write_json(s3 / "probe.json", self.plan)
        manifest = dict(source=cf.digest(self.plan), tasks=self.plan["tasks"], groups=self.plan["groups"])
        cf.write_json(ref / "plan.json", manifest)
        original = [r for r in self.controls if not r["arm"].startswith("oracle_")]

        def read_oracle(directory, reference, job, baseline):
            self.assertEqual(directory, ref)
            self.assertEqual({r["arm"] for r in baseline}, {"baseline"})
            return [r for r in self.controls if r["arm"] == job["arm"] and r["task"] == job["task"]], []

        with patch.object(run.oracle, "prepare", side_effect=lambda *args: (manifest, list(original))), \
                patch.object(run.oracle, "verified", side_effect=read_oracle) as verified:
            plan, rows = run.prepare(self.root, self.root)
            self.assertEqual((verified.call_count, len(rows)), (9, 90))
            self.assertEqual(plan["models"], self.plan["models"])
            cf.write_json(s3 / "probe.json", dict(self.plan, seed=8))
            with self.assertRaisesRegex(ValueError, "plan changed"):
                run.prepare(self.root, self.root)

    def test_reject_unpaired_first_batch_before_recording(self):
        job = next(run.schedule((5,)))
        base = [r for r in self.controls if r["arm"] == "baseline" and r["task"] == job["task"]]
        base[0]["observation"] = "wrong image"
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self.execute(None, self.plan, [job], "", "train",
                         lambda j, p: run.verified(self.dest, self.plan, j, base, p))
        self.assertFalse(cf._receipt(self.dest, "train", job).exists())

    def execute(self, args, plan, jobs, tag, stage, commit):
        self.assertEqual(stage, "train")
        for j in jobs:
            spec = plan["tasks"][j["task"]]
            folder = self.root / j["arm"] / j["task"]
            (folder / "trajectories").mkdir(parents=True)
            cfg = dict(task_suite_name=spec["suite"], starting_task_id=spec["tid"], num_tasks=1,
                       init_state_start=j["start"], num_trials_per_task=5, replan_steps=5, guidance_arm="guided",
                       guidance_stop="first_close", guidance_max_steps=0, seed=7, num_steps_wait=10,
                       resize_size=224, use_custom_conditions=True)
            server = dict(metadata(), training_config="pi05_libero", guidance_strength=j["strength"],
                          scorer_sha256=plan["models"][j["model"]]["sha"])
            cf.write_json(folder/"run_config.json", dict(args=cfg, server_metadata=server,
                          input_modality="vision_language", evaluation_protocol=cf.PROTOCOL))
            for i in range(j["start"], j["start"]+5):
                ep = online.OnlineEpisode("guided", spec["spec"], [i], guidance_stop="first_close")
                ep.initial_observation_sha256 = "obs"
                ep.stop = online.PickStop(0., "first_close")
                ep.metric = SimpleNamespace(step=None, picked=None, outcome="no_pick")
                ep.request(0)
                ep.guided_steps = 5
                traj = dict(status="valid", sent_prompt=spec["prompt"], episode_index=i,
                            following=dict(condition=spec["spec"]["following_condition"], success=False, touched=False),
                            steps=[dict(action=[.1]+[0]*5+[-1], eef_pos=[.2, 0, 0])]*5)
                traj["pick_guidance"] = dict(ep.result(spec["tid"], i, traj), queries=ep.queries)
                cf.write_json(folder/"trajectories"/f"{i}.json", traj)
            commit(j, folder)

    def test_reuse_and_verified_summary(self):
        with patch.object(run, "prepare", return_value=(self.plan, self.controls)), redirect_stdout(StringIO()), \
                patch.object(cf, "execute_batches", side_effect=self.execute) as execute:
            run.main(self.args + ["--dry-run"])
            self.assertFalse(self.dest.exists())
            run.main(self.args + ["--strengths", "5"])
            with self.assertRaises(ValueError):
                run.main(self.args + ["--summary-only"])
            run.main(self.args)
            run.main(self.args + ["--summary-only"])
            self.assertEqual([[j["strength"] for j in call.args[2]] for call in execute.call_args_list],
                             [[5]*6, [7]*6])
            result = cf.read_json(self.dest/"reports/n05/summary.json")
            self.assertEqual(result["requested"], 15)
            self.assertEqual(len(result["overall"]), 10)
            self.assertEqual(result["overall"]["C_last_s7_h0"]["no_pick"], 1.)
            for pair in ("aligned_s5_h0_to_aligned_s7_h0", "C_last_s7_h0_to_oracle_s7_h0"):
                self.assertEqual(result["following_changes"][pair]["valid"], 15)
                self.assertEqual(result["comparisons"][pair]["n"], 15)
            path = self.root/"C_last_s7_h0/spatial02/trajectories/12.json"
            traj = cf.read_json(path)
            traj["pick_guidance"]["initial_observation_sha256"] = "different"
            cf.write_json(path, traj)
            with self.assertRaises(ValueError):
                run.main(self.args + ["--summary-only"])


if __name__ == "__main__":
    unittest.main()
