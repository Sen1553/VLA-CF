"""Exercise paired full episodes without a renderer or a running policy."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from eval import online_pick_guidance as online
from eval.summarize_online_guidance import load_pairs
from eval.test_task_outcome_metrics import CONDITIONS_DIR, load_evaluator_definitions, read_json


def metadata():
    return dict(model_backend="jax", model_type="pi05", scorer_state_mode="none", scorer_sha256="a" * 64,
                input_modality="vision_language", mask_vision_tokens=False, mask_language_tokens=False,
                guidance_stop="client_pick_complete_v1", guidance_rng="per_query_v1", seed=7,
                guidance="direct_xy", guidance_axes="xy", guidance_normalization="unit",
                guidance_strength=0.1, guidance_max_time=0.5, sampling_num_steps=10)


class PickStopTest(unittest.TestCase):
    def test_first_close_is_immediate_and_latched_even_without_lift(self):
        gate = online.PickStop(.1, mode="first_close")
        for i, command in enumerate([-1., 0., .01, -1., 1.]):
            self.assertEqual(gate.update(i, [.04, -.04], command, .1), i == 2)
        self.assertEqual(gate.stop_step, 2)
        with self.assertRaises(ValueError):
            online.PickStop(.1, mode="unknown")

    def test_stable_lift_latched_until_episode_reset(self):
        gate = online.PickStop(0.1)
        for i in range(5):
            self.assertEqual(gate.update(i, [.002, -.002], .8, .14), i == 4)
        self.assertFalse(gate.update(5, [.04, -.04], -1., .04))
        self.assertEqual(gate.stop_step, 4)
        self.assertIsNone(online.PickStop(0.14).stop_step)

    def test_empty_closure_opening_motion_and_low_lift_do_not_trigger(self):
        for width, cmd, z in [(0.001, 1., .14), (.08, 1., .14), (.04, -1., .14),
                              (.04, 1., .12), (None, 1., .14)]:
            gate = online.PickStop(.1)
            for i in range(9):
                gap = width or (.03 + .005 * (i % 2))
                self.assertFalse(gate.update(i, [gap / 2, -gap / 2], cmd, z))

    def test_reopening_resets_minimum_and_invalid_sensors_fail(self):
        gate = online.PickStop(.04)
        for i in range(12):
            self.assertFalse(gate.update(i, [.02, -.02], -1 if i == 3 else 1, .12))
        with self.assertRaises(ValueError):
            gate.update(12, [float("nan"), 0.], 1., .12)

    def test_old_server_and_zero_guidance_fail_before_rollout(self):
        args = SimpleNamespace(guidance_arm="guided", replan_steps=5)
        for server in ({}, dict(metadata(), guidance_strength=0), dict(metadata(), scorer_state_mode="full")):
            with self.assertRaises(ValueError):
                online.check_server(args, server, True)

    def test_guidance_horizon_and_server_strength_checked_before_rollout(self):
        args = load_evaluator_definitions()["Args"](guidance_arm="guided", guidance_stop="first_close")
        self.assertEqual(args.guidance_max_steps, 0)
        self.assertIsNone(args.expected_guidance_strength)
        self.assertEqual(online.check_server(args, metadata(), True), "guided")
        args.expected_guidance_strength = 2.
        args.guidance_max_steps = 5
        with self.assertRaises(ValueError):
            online.check_server(args, metadata(), True)
        server = dict(metadata(), guidance_strength=2.)
        args.expected_scorer_sha256 = "b" * 64
        with self.assertRaises(ValueError):
            online.check_server(args, server, True)
        args.expected_scorer_sha256 = server["scorer_sha256"]
        self.assertEqual(online.check_server(args, server, True), "guided")
        for mode, cap in (("first_close", -5), ("first_close", 7), ("pick_complete", 5)):
            with self.subTest(mode=mode, cap=cap), self.assertRaises(ValueError):
                args.guidance_stop, args.guidance_max_steps = mode, cap
                online.check_server(args, server, True)

    def test_early_episode_end_counts_only_executed_guided_commands(self):
        spec = dict(original_training=dict(suite="suite", task="task"), following_condition="on a b")
        episode = online.OnlineEpisode("guided", spec, [0.], guidance_stop="first_close", guidance_max_steps=5)
        obs = dict(robot0_gripper_qpos=[.04, -.04], robot0_eef_pos=[0., 0., .1])
        with patch.object(online, "FirstPickMetric") as metric:
            metric.return_value.step = None
            episode.begin(None, obs)
            episode.request(0)
            for step in range(3):
                episode.after_action(step, obs, -1., [])
            row = episode.result(0, 0, dict(status="valid", following=dict(success=False)))
        self.assertIsNone(row["stop_step"])
        self.assertEqual((row["guided_steps"], row["guidance_end_reason"]), (3, "episode_end"))


class OutputTagsTest(unittest.TestCase):
    def test_settings_and_arms_have_unambiguous_tags(self):
        args = SimpleNamespace(seed=7, replan_steps=5, guidance_stop="pick_complete")
        small, _ = online.output_tags(args, dict(metadata(), guidance_strength=.5), "guided")
        server = dict(metadata(), guidance_strength=5.0)
        group, guided = online.output_tags(args, server, "guided")
        self.assertNotEqual(small, group)
        self.assertEqual(group, "xy_unit_s5_t0.5_n10_k5_seed7_pick")
        self.assertEqual(guided, "guided_" + group)
        self.assertEqual(online.output_tags(args, server, "baseline"),
                         (group, "baseline_xy_unit_s0_vs5_t0.5_n10_k5_seed7_pick"))
        args.seed = 42
        server.update(guidance_strength=0., guidance_max_time=.25, guidance_axes="xyz",
                      guidance_normalization="capped")
        self.assertEqual(online.output_tags(args, server, "baseline")[1],
                         "baseline_xyz_capped_s0_t0.25_n10_k5_seed7_env42_pick")


class PairedRolloutTest(unittest.TestCase):
    def test_paired_real_evaluator_drops_tail_on_sensor_event_and_continues_to_place(self):
        self._check_rollout("pick_complete", "pick", 6)

    def test_first_close_replans_both_arms_before_reference_pick_and_continues_to_place(self):
        self._check_rollout("first_close", "close", 2)

    def test_capped_guidance_keeps_later_first_close_replan_in_both_arms(self):
        self._check_rollout("first_close", "close_h5", 7, cap=5)

    def test_first_close_still_stops_guidance_before_horizon(self):
        self._check_rollout("first_close", "close_h10", 2, cap=10)

    def _check_rollout(self, mode, tag, stop, *, cap=0):
        ns = load_evaluator_definitions()
        suite = "libero_cf_spatial"
        db = read_json(CONDITIONS_DIR / (suite + ".json"))
        key = next(k for k in db if "/10-" in k)
        spec = ns["_task_metrics"].load_task_metadata(CONDITIONS_DIR, suite, db)[key]
        goal = spec["following_condition"]
        target = goal.split()[1]
        distractor = next(c.split()[1] for c in spec["conditions"] if c.split()[1] != target)
        task = SimpleNamespace(problem_folder=suite, bddl_file=key.split("/")[1], language="pick the specified bowl")
        requests, executed = [], []

        class Env:
            def __init__(self):
                self.env = self
                self.objects_dict = {target: target, distractor: distractor}
                self.obj_body_id = {target: 0, distractor: 1}
                self.robots = [SimpleNamespace(gripper=object())]
                self.sim = SimpleNamespace(data=SimpleNamespace(body_xpos=np.zeros((2, 3))))
                self.seed = self.set_custom_conditions = self.set_success_any_conditions = Mock()
                self.close = Mock()

            def reset(self):
                self.count = -1
                self.sim.data.body_xpos[:] = 0
                self.selected = None
                requests.append([])
                executed.append([])

            def set_init_state(self, state):
                assert state[0] in (20, 21)
                return self.obs()

            def obs(self):
                return dict(agentview_image=np.zeros((2, 2, 3), np.uint8),
                            robot0_eye_in_hand_image=np.zeros((2, 2, 3), np.uint8),
                            robot0_eef_pos=np.array([0., 0., .04 if self.count >= 3 else 0.]),
                            robot0_eef_quat=np.array([0., 0., 0., 1.]),
                            robot0_gripper_qpos=np.array([.01, -.01]))

            def _check_grasp(self, gripper, name):
                return self.selected == name

            def step(self, action):
                self.count += 1
                if self.count > 0:
                    executed[-1].append(action[0])
                    if self.selected is None:
                        self.selected = target if action[0] else distractor
                    # Reference pick on action 4. Sensor lift on action 6,
                    # two steps later and in the middle of the second chunk.
                    self.sim.data.body_xpos[self.obj_body_id[self.selected], 2] = .04
                return self.obs(), 0., self.count >= 14, {}

            def evaluate_conditions(self, conditions):
                return {c: self.count >= 14 and c.split()[1] == self.selected for c in conditions}

        def infer(request):
            self.assertEqual(set(request), {"observation/image", "observation/wrist_image",
                                            "observation/state", "prompt", "guidance_enabled", "guidance_query_key"})
            requests[-1].append(request)
            actions = np.zeros((10, 7))
            actions[:, 6] = 1.
            if mode == "first_close":
                actions[:max(0, stop - len(executed[-1])), 6] = -1.
            actions[:, 0] = float(request["guidance_enabled"])
            return {"actions": actions}

        client = SimpleNamespace(get_server_metadata=lambda: dict(metadata(), guidance_strength=5.), infer=infer)
        benchmark = SimpleNamespace(name=suite, n_tasks=15, get_task=lambda i: task if i == 9 else None,
                                    get_task_init_states=lambda i: np.arange(50)[:, None])
        ns.update({
            "__package__": "eval", "benchmark": SimpleNamespace(get_benchmark_dict=lambda: {suite: lambda: benchmark}),
            "_websocket_client_policy": SimpleNamespace(WebsocketClientPolicy=lambda *_: client),
            "datetime": SimpleNamespace(now=lambda: SimpleNamespace(strftime=lambda _: "time")),
            "tqdm": SimpleNamespace(tqdm=lambda x: x), "get_libero_path": lambda _: str(CONDITIONS_DIR),
            "_load_custom_conditions_db": lambda _: db, "_get_libero_env": lambda *_: (Env(), task.language),
            "_setup_logging": Mock(), "_save_points_as_ply": Mock(), "_quat2axisangle": lambda _: np.zeros(3),
            "_get_gripper_contact_body_names": Mock(return_value=set()),
            "_resolve_instance_root_body_name": lambda e, name: name,
            "image_tools": SimpleNamespace(convert_to_uint8=lambda im: im, resize_with_pad=lambda im, *_: im),
            "imageio": SimpleNamespace(mimwrite=Mock()),
        })
        args = ns["Args"](task_suite_name=suite, starting_task_id=9, num_tasks=1, init_state_start=20,
                          num_trials_per_task=2, num_steps_wait=1, guidance_arm="paired",
                          guidance_stop=mode, guidance_max_steps=cap, low_load=True)
        previous = os.getcwd()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            try:
                os.chdir(tmp)
                with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep") as pause, \
                        patch.object(online.picks, "_check_linux_host") as check:
                    ns["eval_libero"](args)
                self.assertEqual(pause.call_count, 16)
                self.assertEqual(check.call_count, 18)
                group = Path("rollouts/pi05/xy_unit_s5_t0.5_n10_k5_seed7_" + tag)
                report = read_json(group / "spatial10-guided-i020-021-time" / "paired_guidance.json")
                rows, excluded, settings = load_pairs([group])
                self.assertEqual((len(rows), excluded, settings["guidance_strength"]), (2, 0, 5.))
                self.assertEqual(settings["guidance_stop"], "client_" + mode + "_v1")
                if cap:
                    self.assertEqual(settings["guidance_max_steps"], cap)
                else:
                    self.assertNotIn("guidance_max_steps", settings)
                for path in group.glob("*/run_config.json"):
                    config = read_json(path)
                    self.assertEqual(config["online_settings"], settings)
                    self.assertEqual(config["server_metadata"]["guidance_stop"], "client_pick_complete_v1")
                stems = {p.stem for p in group.glob("*/trajectories/*.json")}
                self.assertEqual(len(stems), 4)
                self.assertIn(f"rollout_spatial10_guided_xy_unit_s5_t0.5_n10_k5_seed7_{tag}_020_following_only", stems)
                self.assertIn(f"rollout_spatial10_baseline_xy_unit_s0_vs5_t0.5_n10_k5_seed7_{tag}_020_deviation_only", stems)
                for writer, index in ((ns["imageio"].mimwrite, 0), (ns["_save_points_as_ply"], 1)):
                    self.assertEqual({call.args[index].stem for call in writer.call_args_list}, stems)
                if cap and cap <= stop:
                    # Changing only a query flag leaves the episode summary intact.
                    # The loader must enforce the cap independently of first close.
                    path = next(group.glob("*-guided-*/trajectories/*.json"))
                    trajectory = read_json(path)
                    queries = trajectory["pick_guidance"]["queries"]
                    self.assertEqual([q["step"] for q in queries], [0, 5, 8, 13])
                    self.assertFalse(queries[1]["guidance_enabled"])
                    queries[1]["guidance_enabled"] = True
                    path.write_text(json.dumps(trajectory), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_pairs([group])
            finally:
                os.chdir(previous)
        self.assertEqual(report["wrong_to_correct"], 2)
        self.assertEqual(report["guided"]["following_success_rate"], 1.)
        self.assertEqual(report["baseline"]["following_success_rate"], 0.)
        guided_steps = min(stop + 1, cap) if cap else stop + 1
        for i in range(2):
            g, b = requests[i], requests[i+2]
            self.assertEqual([q["guidance_query_key"] for q in b], [q["guidance_query_key"] for q in g])
            self.assertEqual([q["guidance_enabled"] for q in b], [False]*4)
            self.assertEqual([q["guidance_enabled"] for q in g], [True, guided_steps > 5, False, False])
            self.assertEqual(executed[i], [1.]*guided_steps + [0.]*(14-guided_steps))
            self.assertEqual(executed[i+2], [0.]*14)
            row = report["episodes"]["guided"][i]
            self.assertEqual((row["reference_step"], row["stop_step"], row["discarded_actions"]),
                             (4, stop, 4 - stop % 5))
            baseline = report["episodes"]["baseline"][i]
            self.assertEqual((baseline["stop_step"], baseline["discarded_actions"]), (stop, 4 - stop % 5))
            if cap:
                self.assertEqual((row["guidance_max_steps"], baseline["guidance_max_steps"]), (cap, cap))
                self.assertEqual((row["guided_steps"], baseline["guided_steps"]), (guided_steps, 0))
                self.assertEqual(row["guidance_end_reason"], "max_steps" if cap <= stop else "first_close")
                self.assertEqual(baseline["guidance_end_reason"], "baseline")
            self.assertEqual(row["init_state_id"], 20+i)


if __name__ == "__main__":
    unittest.main()
