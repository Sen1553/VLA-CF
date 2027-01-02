"""CPU tests for matched policy sampling, simulator branches and resumption."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval import train6_direction as run, train6_direction_metrics as metrics
from eval import train6_policy as policy


J = np.tile(np.eye(2), (1, 5))
GOALS = [[.1, 0, 0], [-.1, 0, 0]]
IDS = ["apple_1", "bowl_1"]


def point(t, x):
    d = [100-x, 100+x]
    return dict(step=t, eef=[x/1000., 0., 0.], goals=GOALS, xy_mm=d, xyz_mm=d)


def pair(**kwargs):
    plus = np.tile([1., 0., 0., 0., 0., 0., -1.], (5, 1))
    return dict(base=plus*0, guided=plus, gradient=plus[:, :2], flow_gradients=np.stack([plus[:, :2]]*5))


def capture(scene, spec, traj, starts, ids, atol):
    active = traj["arm"] != "baseline"
    commands = pair()["guided" if active else "base"]
    positions = [point(i, i if active else 0) for i in range(6)]
    cam = np.zeros((2, 2, 3), np.uint8)
    w = dict(step=0, guidance_query_key=7, guidance_enabled=active, executed_steps=5,
             image=cam, wrist_image=cam, state=np.zeros(8), actions=commands,
             start_eef=np.zeros(3), endpoint=np.array(positions[-1]["eef"]), goals=np.array(GOALS))
    return dict(windows=[w], close=None, trace=positions)


def branches(*args, full_base=False):
    paths = dict(base=[point(i, 0) for i in range(6)], guided=[point(i, i) for i in range(6)])
    if full_base:
        paths["base_lookahead"] = paths["base"]
    return paths


class DirectionTest(unittest.TestCase):
    def test_oracle_uses_full_local_off_even_when_guided_closes_early(self):
        w = dict(goals=GOALS, executed_steps=2)
        off = branches()["base"]
        scores = pair()
        scores["flow_gradients"][0] *= -1
        aligned = metrics.oracle_alignment(J, w, scores, off)
        self.assertAlmostEqual(aligned["oracle_grad_cos"], 1.)
        self.assertAlmostEqual(aligned["oracle_flow_cos"], .6)
        off[-1] = point(5, 150)
        self.assertAlmostEqual(metrics.oracle_alignment(J, w, scores, off)["oracle_grad_cos"], -1.)
        off[-1] = point(5, 100)
        for missing in (off, off[:3]):
            row = metrics.oracle_alignment(J, w, scores, missing)
            self.assertIsNone(row["oracle_grad_cos"])
            self.assertIsNone(row["oracle_flow_cos"])

    def test_strength_plan_binds_source_and_heads(self):
        tasks = {name: {} for name in run.TASKS}
        source = dict(tasks=tasks, groups=tasks, seed=7, models={"aligned": "v1"}, preferences_dir="prefs")
        subset = {t: tasks[t] for t in run.PHASE_TASKS}
        plan = dict(source=run.cf.digest(source), models=source["models"], seed=7, preferences_dir="prefs",
                    tasks=subset, groups=subset, purpose="train6_strengths_xy_v1", schema=run.cf.PROCEDURE,
                    choices=[[5, 0], [7, 0]])
        with patch.object(run.cf, "read_json", return_value=plan):
            self.assertEqual(run.sources.load_strength_plan(Path("."), source), plan)
            plan["models"] = {"aligned": "other"}
            with self.assertRaisesRegex(ValueError, "S7 settings"):
                run.sources.load_strength_plan(Path("."), source)

    def test_read_only_strength_batches_verify_all_five_before_slicing(self):
        source = dict(groups={"ood11": {str(i): str(i) for i in range(5)}})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "trajectories"
            folder.mkdir()
            for i in range(5):
                run.cf.write_json(folder / f"{i}.json", dict(status="valid", episode_index=i,
                                                            pick_guidance=dict(init_state_id=i)))

            def read(dest, stage, plan, job, verify):
                self.assertTrue(verify)
                self.assertEqual(stage, "train")
                control = job["arm"] == "baseline"
                self.assertEqual(dest.name, "train6_s3_h0_seed7" if control else "train6_strengths_xy_v1")
                self.assertEqual(job["strength"], 3 if control else strength)
                return [dict(arm=job["arm"], task="ood11", init=i, group=str(i), scene="s",
                             prompt="apple", target="apple_1", observation="obs", key=i, touch=False,
                             status="valid", pick="wrong", success=False, directory=temp) for i in range(5)]
            with patch.object(run.cf, "read_batch", side_effect=read) as read_batch:
                for strength in (5, 7):
                    arm = f"C_last_s{strength}_h0"
                    result = run.sources.strength_episodes(root, source, source, "ood11", arm, 1)
                    self.assertEqual(list(result), [0])
                self.assertEqual(read_batch.call_count, 4)
                run.cf.write_json(folder / "4.json", dict(status="invalid_initial", episode_index=4,
                                                           pick_guidance=dict(init_state_id=4)))
                with self.assertRaisesRegex(ValueError, "Invalid or duplicate"):
                    run.sources.strength_episodes(root, source, source, "ood11", "C_last_s7_h0", 1)

    def test_local_physics_and_partial_close(self):
        w = capture(None, None, dict(arm="baseline"), None, None, 0)["windows"][0]
        draws = dict(pair(), max_action_error=0)
        paths = branches()
        result = metrics.measure(IDS, J, w, draws, paths)
        self.assertAlmostEqual(result["grad_cos"], 1.)
        self.assertAlmostEqual(result["flow_cos"], 1.)
        self.assertAlmostEqual(result["delta_cos"], 1.)
        self.assertAlmostEqual(result["grad_gap"], 2.)
        self.assertAlmostEqual(result["gain_mm"], 5.)
        self.assertAlmostEqual(result["relative_gain_mm"], 10.)
        paths["guided"] = paths["guided"][:3]
        result = metrics.measure(IDS, J, w, draws, paths)
        self.assertEqual(result["common_steps"], 2)
        self.assertAlmostEqual(result["gain_mm"], 2.)
        self.assertIsNone(result["grad_cos"])
        paths["base"][0]["eef"][0] = .1
        with self.assertRaisesRegex(ValueError, "origin"):
            metrics.measure(IDS, J, w, draws, paths)

    def test_only_executed_actions_enter_parity_check(self):
        frame = capture(None, None, dict(arm="aligned"), None, None, 0)
        w = frame["windows"][0]
        w["executed_steps"] = 3
        w["actions"][3:] = 99
        obs = {k: [w[k]] for k in run.ARRAYS}
        self.assertEqual(run.predict(pair, obs, frame, "apple", 0)[0]["max_action_error"], 0)
        w["actions"][2, 0] = 0.
        with self.assertRaisesRegex(ValueError, "mismatch"):
            run.predict(pair, obs, frame, "apple", 1e-5)

    def test_resume_end_to_end_without_real_policy_or_env(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("assets", "params"):
                (root / name).mkdir()
            plan = dict(models={m: dict(path=m) for m in run.MODELS}, seed=7, tasks={
                "ood11": dict(target=IDS[0], prompt="apple", spec=dict(
                    conditions=["on " + name + " plate_1" for name in IDS]))})
            def data(train, source, task, arm, n):
                return {i: dict(arm=arm, following=dict(touched=False), pick_guidance=dict(
                    arm="guided" if arm != "baseline" else arm,
                    queries=[dict(step=0, guidance_enabled=arm != "baseline")],
                    stop_step=None, picked_object=None, following_success=False)) for i in range(n)}
            options = ["--work-dir", folder, "--pi", folder, "--tasks", "ood11", "--n", "1"]
            with patch.object(run.sources, "load_plan", return_value=plan), \
                    patch.object(run.sources, "response", return_value=dict(matrix=J.tolist())), \
                    patch.object(run.sources, "episodes", side_effect=data), \
                    patch.object(run.fixed, "_check_scene"), patch.object(run.fixed, "_check_controller"), \
                    patch.object(run, "open_scene", return_value=nullcontext(1)), \
                    patch.object(run.sim, "query_steps", return_value=[0]), \
                    patch.object(run.sim, "capture", side_effect=capture) as capt, \
                    patch.object(run.sim, "replay_commands", side_effect=branches) as replay, \
                    patch.object(policy, "build", return_value=pair) as build, redirect_stdout(StringIO()):
                run.main(["check"] + options)
                self.assertFalse((root / "train6_direction_xy_v1").exists())
                for repeat in range(2):
                    run.main(["prepare"] + options)
                    for name in run.MODELS:
                        run.main(["score", "--model", name] + options)
                    run.main(["replay"] + options)
                    run.main(["summary"] + options)
                self.assertEqual((capt.call_count, replay.call_count, build.call_count), (3, 4, 2))
                report = run.cf.read_json(root / "train6_direction_xy_v1/reports/n01_ood11/summary.json")
                self.assertEqual(report["trajectories"], 3)
                self.assertEqual(report["paired_queries"], 4)
                self.assertEqual(report["max_action_error"], 0.)
                with patch.object(run.sources, "load_strength_plan", return_value={"seed": 7}), \
                        patch.object(run.sources, "strength_episodes", side_effect=lambda root, *a: data(*a)):
                    for strength in (3, 5, 7):
                        args = options + ["--strength", str(strength)]
                        for repeat in range(2):
                            run.main(["prepare"] + args)
                            for name in run.MODELS:
                                run.main(["score", "--model", name] + args)
                            run.main(["replay"] + args)
                            run.main(["summary"] + args)
                        self.assertEqual(build.call_args.kwargs["strength"], strength)
                        self.assertIsNone(capt.call_args.args[3])
                        folder = root / f"train6_direction_s{strength}_xy_v1/reports/n01_ood11"
                        phase = run.cf.read_json(folder / "summary.json")
                        self.assertEqual((phase["trajectories"], phase["paired_queries"]), (2, 2))
                        self.assertEqual(len(phase["by_phase"]), 6)
                        self.assertAlmostEqual(phase["by_phase"][0]["oracle_flow_cos"], 1.)
                        self.assertEqual(phase["plan"]["strength"], strength)
                        self.assertEqual("sweep" in phase["plan"], strength != 3)
                    self.assertEqual((capt.call_count, replay.call_count, build.call_count), (9, 10, 8))
                next((root / "train6_direction_xy_v1").rglob("obs.npz")).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Invalid cached"):
                    run.main(["prepare"] + options)


if __name__ == "__main__":
    unittest.main()
