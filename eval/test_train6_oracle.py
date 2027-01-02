"""Exercise Oracle geometry, protocol isolation and full scheduling without a GPU."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from eval import cf19_online as cf, online_pick_guidance as online
from eval import train6_oracle as run, train6_oracle_client as oc
from eval.test_online_pick_guidance import metadata


class OracleTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dest = self.root / "train6_oracle_xy_v1"
        self.matrix = np.tile(np.eye(2), (1, 5))
        specs = cf.catalog()
        self.plan = dict(tasks={t: specs[t] for t in oc.TASKS}, seed=7, schema=oc.PROTOCOL,
                         manifest=str(self.dest / "plan.json"), matrix=self.matrix.tolist(),
                         pi_sha="p", model_source={"model":"version"}, jacobian_sha="j",
                         groups={}, reference={})
        self.server = dict(metadata(), guidance="oracle_xy", scorer_sha256=None, oracle_protocol=oc.PROTOCOL,
                           training_config="pi05_libero", guidance_strength=3., oracle_jacobian_sha256="j",
                           oracle_pi_sha256="p", oracle_model_source_sha256=self.plan["model_source"])
        self.actions = np.zeros((10, 7))
        self.actions[:, 6] = -1

    def test_unit_projection_and_degenerate(self):
        J = self.matrix.copy()
        J[:, :2] *= 2.
        result = oc.direction(J, [4, 2], [1, -2])
        self.assertAlmostEqual(np.linalg.norm(result), 1., places=6)
        np.testing.assert_allclose(result[0], np.array([6, 8])/np.sqrt(200))
        np.testing.assert_allclose(result[-1], result[0]/2)
        self.assertFalse(oc.direction(J, [1, 0], [1, 0]).any())
        with self.assertRaises(ValueError):
            oc.direction(J, [1, np.nan], [1, 0])

    def test_isolation_and_commands(self):
        args = SimpleNamespace(guidance_arm="guided", replan_steps=5, guidance_stop="first_close")
        with self.assertRaisesRegex(ValueError, "Oracle"):
            online.check_server(args, self.server, True)
        args.oracle_plan = self.plan["manifest"]
        with self.assertRaisesRegex(ValueError, "Oracle"):
            online.check_server(args, metadata(), True)
        self.assertEqual(online.check_server(args, self.server, True), "guided")
        with self.assertRaisesRegex(ValueError, "calibration"):
            oc.check_metadata(self.plan, dict(self.server, oracle_jacobian_sha256="wrong"))
        jobs = list(run.schedule(oc.TASKS, oc.STRENGTHS))
        self.assertEqual(len(jobs), 9)
        self.assertEqual(sum(j["count"] for j in jobs), 45)
        self.assertEqual({(j["task"], j["start"]) for j in jobs},
                         {("spatial05", 4), ("ood11", 0), ("spatial02", 12)})
        self.assertIn("pick_scorer.serve_oracle", cf.server_args("py","pi",self.plan,jobs[0],8000))
        args = cf.client_args(self.plan, jobs[0], 8000, "cf19_oracle_dummy")
        self.assertIn("--args.oracle_plan", args)
        self.assertNotIn("--args.expected_scorer_sha256", args)

    def test_same_key_local_lookahead_and_first_chunk_check(self):
        app = object.__new__(oc.Oracle)
        app.plan, app.task, app.shadow = self.plan, "ood11", Mock()
        app.shadow.endpoint.return_value = np.array([.1, .2])
        self.plan["reference"][app.task] = {"0": dict(first_actions=self.actions[:5].tolist(),
                                                     group="group", observation="image")}
        spec = self.plan["tasks"][app.task]
        evidence = Mock(object_names=["other",spec["target"]])
        evidence.positions.return_value = np.array([[.1, .5, .1],[.2, .2, .1]])
        experiment = SimpleNamespace(target=spec["target"], metric=SimpleNamespace(evidence=evidence),
                                     initial_observation_sha256="image", group="group")
        client = Mock()
        client.infer.return_value = {"actions": self.actions}
        def call():
            req = dict(prompt=spec["prompt"], guidance_enabled=True, guidance_query_key=910)
            experiment.queries = [dict(req, step=0)]
            app.prepare(client, req, experiment, None, dict(robot0_eef_pos=[0,0,0]), None, [], [], 0, [])
            return req
        req = call()
        self.assertEqual(client.infer.call_count, 1)
        self.assertEqual(client.infer.call_args[0][0], dict(prompt=spec["prompt"], guidance_enabled=False,
                                                           guidance_query_key=910))
        self.assertTrue(req["guidance_enabled"])
        np.testing.assert_allclose(req["oracle_raw_xy"][:,0], 1/np.sqrt(5))
        self.assertFalse(req["oracle_raw_xy"][:,1].any())
        self.actions[0, 2] = .001
        with self.assertRaisesRegex(ValueError, "baseline"):
            call()

    def test_resume_pilot_and_validate_saved_batches(self):
        # Mock the physics only. Use the actual handshake, checked receipts and aggregation.
        controls = []
        for task, spec in self.plan["tasks"].items():
            groups, refs = {}, {}
            start = run.probe.STARTS[task]
            for i in range(start, start+5):
                episode = online.OnlineEpisode("guided", spec["spec"], [i], guidance_stop="first_close")
                groups[str(i)] = episode.group
                refs[str(i)] = dict(group=episode.group, observation="obs", first_actions=self.actions[:5].tolist())
                key = online.picks.guidance_query_key(episode.group, 0, 0)
                for arm in run.probe.ARMS:
                    controls.append(dict(arm=arm, task=task, init=i, scene=spec["scene"], group=episode.group,
                                         observation="obs", key=key, prompt=spec["prompt"], target=spec["target"],
                                         status="valid", pick="wrong", success=False, touch=False,
                                         guided_steps=0, first_xy=[[0.,0.]]*5, picked="other", directory="old"))
            self.plan["groups"][task], self.plan["reference"][task] = groups, refs
        def execute(args, plan, todo, tag, stage, commit):
            for job in todo:
                spec = plan["tasks"][job["task"]]
                folder = self.root / job["arm"] / job["task"]
                (folder / "trajectories").mkdir(parents=True)
                cfg = dict(task_suite_name=spec["suite"], starting_task_id=spec["tid"], num_tasks=1,
                           init_state_start=job["start"], num_trials_per_task=5, replan_steps=5,
                           guidance_arm="guided", guidance_stop="first_close", guidance_max_steps=0,
                           seed=7, num_steps_wait=10, resize_size=224, use_custom_conditions=True,
                           oracle_plan=plan["manifest"])
                server = dict(self.server, guidance_strength=job["strength"])
                cf.write_json(folder/"run_config.json", dict(args=cfg, server_metadata=server,
                               input_modality="vision_language", evaluation_protocol=cf.PROTOCOL))
                for i in range(job["start"], job["start"]+5):
                    episode = online.OnlineEpisode("guided", spec["spec"], [i], guidance_stop="first_close")
                    episode.initial_observation_sha256 = "obs"
                    episode.metric = SimpleNamespace(step=None, picked=None, outcome="no_pick")
                    episode.stop = online.PickStop(0., "first_close")
                    episode.request(0)
                    episode.queries[0]["oracle"] = dict(target_xy=[1,0], start_xy=[0,0], base_end_xy=[.1,0],
                        raw_xy=oc.direction(self.matrix,[1,0],[.1,0]).tolist(), base_actions=self.actions[:5].tolist())
                    episode.guided_steps = 5
                    traj = dict(status="valid", sent_prompt=spec["prompt"], episode_index=i,
                                following=dict(condition=spec["spec"]["following_condition"], success=False, touched=False),
                                steps=[dict(action=[.1]+[0]*5+[-1], eef_pos=[.2,0,0])]*5)
                    traj["pick_guidance"] = dict(episode.result(spec["tid"], i, traj), queries=episode.queries)
                    cf.write_json(folder/"trajectories"/f"{i}.json", traj)
                commit(job, folder)
        args = ["--work-dir", str(self.root), "--pi", str(self.root), "--policy-python", __file__]
        for d in ["params","assets"]:
            (self.root/d).mkdir()
        with patch.object(run, "prepare", return_value=(self.plan,controls)), patch.object(
                run.fixed, "_check_scene"), patch.object(cf, "execute_batches", side_effect=execute) as exe, redirect_stdout(StringIO()):
            run.main(args+["--dry-run"])
            self.assertFalse(self.dest.exists())
            run.main(args+["--pilot"])
            run.main(args)
            run.main(args+["--summary-only"])
            self.assertEqual([len(call[0][2]) for call in exe.call_args_list], [1,8])
            summary = cf.read_json(self.dest/"reports/n05/summary.json")
            self.assertEqual(summary["requested"], 15)
            self.assertEqual(len(summary["overall"]), 6)
            self.assertAlmostEqual(summary["local_xy"]["oracle_s3_h0"]["spatial05"]["gain_mm"],100.)
            p = self.root/"oracle_s3_h0/spatial05/trajectories/4.json"
            traj = cf.read_json(p)
            traj["pick_guidance"]["queries"][0]["oracle"]["raw_xy"][0][0] *= -1
            cf.write_json(p,traj)
            with self.assertRaisesRegex(ValueError, "geometry"):
                run.main(args+["--summary-only"])


if __name__ == "__main__":
    unittest.main()
