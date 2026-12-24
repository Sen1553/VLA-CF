"""CAG and PSG through the local CF evaluator without a GPU, simulator or network."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from eval import inference_methods as methods
from eval.compare_inference_methods import compare
from eval.test_task_outcome_metrics import (
    CONDITIONS_DIR,
    ROOT,
    contact_sim,
    load_evaluator_definitions,
    read_json,
)


spec = importlib.util.spec_from_file_location("serve_methods", ROOT / "openpi-cf/scripts/serve_policy_methods.py")
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


@contextlib.contextmanager
def temporary_workdir():
    previous = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            yield
        finally:
            os.chdir(previous)


def metadata(method):
    info = dict(
        inference_method=method,
        method_protocol="pi05_cf_v1",
        model_type="pi05",
        model_backend="jax",
        training_config="pi05_libero",
        sampling_num_steps=10,
        seed=7,
        checkpoint="pi05_libero",
        guidance_rng="psg_query_noise_v1",
        guidance_scope="full_episode",
        state_input_mode="none",
    )
    if method == "cag_tf":
        return dict(info, policy_mode=method, cag_uncond_empty_prompt=False, cag_guidance_scale=1.5)
    a, b = server.PSG_WEIGHTS[method]
    return dict(
        info,
        psg_a=a,
        psg_b=b,
        input_modality="vision_language",
        mask_language_tokens=False,
        mask_vision_tokens=False,
    )


class MethodContractTest(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(server.parse_args(["--method", "cag_tf"]).guidance_scale, 1.5)
        for name, weights in [("psg", (5, 1)), ("psg_g", (5, 0)), ("psg_d", (0, 1))]:
            args = server.parse_args(["--method", name])
            self.assertEqual((args.psg_a, args.psg_b), weights)
        for args in ["psg --guidance-scale 2", "cag_tf --psg-b 1", "psg --psg-a nan", "psg_d --psg-b 2"]:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                server.parse_args(["--method"] + args.split())

    def test_cag_uses_release_sampler_defaults(self):
        class Model:
            def sample_actions(self, *, num_steps=10):
                pass

        train = SimpleNamespace(
            name="pi05_libero",
            model=SimpleNamespace(
                pi05=True,
                discrete_state_input=False,
                mask_language_tokens=False,
                mask_vision_tokens=False,
                action_horizon=10,
                action_dim=32,
            ),
        )
        base = SimpleNamespace(_model=Model(), metadata={"model_backend": "jax"})
        load = Mock(return_value=base)
        cag = Mock()
        training = SimpleNamespace(config=SimpleNamespace(get_config=lambda name: train), checkpoints=Mock())
        modules = {
            "openpi": SimpleNamespace(training=training),
            "openpi.training": training,
            "openpi.training.checkpoints": training.checkpoints,
            "openpi.policies": SimpleNamespace(policy_config=SimpleNamespace(create_trained_policy=load)),
            "serve_policy_TF": SimpleNamespace(CounterfactualActionGuidedPolicy=cag),
        }
        args = server.parse_args(["--method", "cag_tf"])
        with patch.dict(sys.modules, modules):
            policy = server.create_policy(args)
        # An explicit num_steps kwarg changes JAX tracing, even when equal to the default.
        load.assert_called_once_with(train, args.checkpoint_dir, require_jax=True)
        cag.assert_called_once_with(base, guidance_scale=1.5, uncond_empty_prompt=False)
        self.assertEqual(policy.metadata["sampling_num_steps"], 10)

    def test_reject_mismatched_protocol_and_stopping(self):
        Args = load_evaluator_definitions()["Args"]
        for method in ["cag_tf", "psg", "psg_g", "psg_d"]:
            settings = methods.settings(Args(expected_method=method), metadata(method), {"a": ["b"]}, {"a": {}})
            self.assertEqual(settings["method"], method)
        for args in [
            Args(expected_method="cag_tf"),
            Args(guidance_stop="first_close"),
            Args(guidance_stop="pick_complete"),
            Args(guidance_max_steps=10),
            Args(replan_steps=1),
        ]:
            with self.assertRaises(ValueError):
                methods.settings(args, metadata("psg"), {"a": ["b"]}, {"a": {}})
        for invalid in [
            {},
            dict(metadata("cag_tf"), cag_uncond_empty_prompt=True),
            dict(metadata("psg_d"), psg_a=5),
            dict(metadata("psg"), guidance_scope="first_close"),
        ]:
            with self.assertRaises(ValueError):
                methods.settings(Args(), invalid, {"a": ["b"]}, {"a": {}})

    def test_paired_noise_delivered_to_sampler(self):
        guided = Mock()
        guided.infer.return_value = {"actions": np.ones((10, 7))}
        policy = server.MethodPolicy(guided, metadata("psg"))
        noise = methods.query_noise(7, 2, 0, 3)
        expected = np.random.default_rng([7, 2, 0, 3]).standard_normal((10, 32)).astype(np.float32)
        np.testing.assert_array_equal(noise, expected)
        request = {"prompt": "pick up the bowl", "noise": noise}
        policy.infer(request)
        guided.infer.assert_called_once_with({"prompt": request["prompt"]}, noise=noise)
        self.assertIs(request["noise"], noise)
        for bad in [None, noise[0], noise.astype(np.float64), noise * np.nan]:
            with self.assertRaises(ValueError):
                policy.infer(dict(request, noise=bad))
        guided.infer.return_value = {"actions": np.ones((10, 32))}
        with self.assertRaises(ValueError):
            policy.infer(request)

    def test_nearest_geometry_includes_fixtures_and_ignores_robot(self):
        sim = contact_sim(["cup_1", "cup_1_handle", "basket_1"])
        sim.data.geom_xpos = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.3, 0.0, 0.0], [0.9, 0.0, 0.0]])
        env = SimpleNamespace(
            sim=sim,
            env=SimpleNamespace(objects_dict={"cup_1": 0, "cup_1_handle": 1}, fixtures_dict={"basket_1": 2}),
        )
        self.assertEqual(methods.nearest_entity(env, np.zeros(3)), ("cup_1_handle", 0.3))
        self.assertEqual(methods.nearest_entity(env, np.ones(3))[0], "basket_1")

    def test_valid_misses_and_macro(self):
        metrics = methods.GraspMetrics()
        episode = methods.MethodEpisode({"following_condition": "on bowl_1 plate_1"}, [1], 1, 0, 7)
        metrics.add("error", episode.result("error"))
        metrics.add("invalid", episode.result("invalid_initial"))
        episode.pick = SimpleNamespace(picked=None, outcome="no_pick", step=None)
        metrics.add("a", episode.result("valid"))
        metrics.add("a", dict(reach=True, first_pick="ambiguous"))
        metrics.add("b", dict(reach=True, first_pick="correct"))
        result = metrics.summary()
        self.assertEqual(result["pooled"]["valid"], 3)
        self.assertEqual(result["pooled"]["reach_rate"], 2 / 3)
        self.assertEqual(result["pooled"]["correct_first_pick_rate"], 1 / 3)
        self.assertEqual(result["macro"], dict(reach_rate=0.75, correct_first_pick_rate=0.5))
        self.assertIsNone(result["tasks"]["invalid"]["reach_rate"])


class MethodRolloutTest(unittest.TestCase):
    def test_sixth_goal_terminates_and_first_close_does_not_replan(self):
        suite = "libero_cf_object"
        db = read_json(CONDITIONS_DIR / (suite + ".json"))
        key = next(k for k in db if "/01-" in k)
        subjects = [c.split()[1] for c in db[key]]
        self.assertEqual(len(subjects), 6)
        task = SimpleNamespace(
            problem_folder=suite, bddl_file=key.split("/")[1], language="pick the cream cheese"
        )
        benchmark = SimpleNamespace(
            name=suite, n_tasks=1, get_task=lambda i: task, get_task_init_states=lambda i: np.arange(4)[:, None]
        )
        obs = dict(
            agentview_image=np.zeros((2, 2, 3), np.uint8),
            robot0_eye_in_hand_image=np.zeros((2, 2, 3), np.uint8),
            robot0_eef_pos=np.zeros(3),
            robot0_eef_quat=np.array([0.0, 0.0, 0.0, 1.0]),
            robot0_gripper_qpos=np.zeros(2),
        )
        sim = contact_sim(subjects, [subjects[-1]])
        sim.data.geom_xpos = np.arange(7)[:, None] * np.ones((1, 3))
        sim.data.body_xpos = np.zeros((6, 3))
        env = Mock(sim=sim, robots=[SimpleNamespace(gripper=object())])
        env.env = SimpleNamespace(
            objects_dict={k: k for k in subjects},
            obj_body_id={k: i for i, k in enumerate(subjects)},
            _check_grasp=lambda gripper, obj: obj == subjects[-1],
        )
        env.set_init_state.return_value = obs
        env.evaluate_conditions.side_effect = lambda conditions: {
            c: c == db[key][-1] and env.step.call_count == 13 for c in conditions
        }

        def step(action):
            # One settling step and 12 policy steps. First close on the requested object,
            # then a different object moves with the hand and satisfies the sixth condition.
            if env.step.call_count >= 6:
                sim.data.body_xpos[-1, 2] = obs["robot0_eef_pos"][2] = 0.04
            return obs, 0.0, env.step.call_count == 13, {}

        env.step.side_effect = step
        actions = np.zeros((10, 7))
        actions[2:, 6] = 1.0
        infer = Mock(return_value={"actions": actions})
        ns = load_evaluator_definitions()
        ns.update(
            {
                "__package__": "eval",
                "benchmark": SimpleNamespace(get_benchmark_dict=lambda: {suite: lambda: benchmark}),
                "datetime": SimpleNamespace(now=lambda: SimpleNamespace(strftime=lambda _: "time")),
                "tqdm": SimpleNamespace(tqdm=lambda x: x),
                "get_libero_path": lambda _: str(CONDITIONS_DIR),
                "_load_custom_conditions_db": lambda _: db,
                "_get_libero_env": lambda *_: (env, task.language),
                "_setup_logging": Mock(),
                "_save_points_as_ply": Mock(),
                "_quat2axisangle": lambda _: np.zeros(3),
                "image_tools": SimpleNamespace(convert_to_uint8=lambda im: im, resize_with_pad=lambda im, *_: im),
                "imageio": SimpleNamespace(mimwrite=Mock()),
            }
        )
        with temporary_workdir():
            folders = []
            for method in ("psg", "cag_tf"):
                env.reset_mock()
                infer.reset_mock()
                sim.data.body_xpos[:] = obs["robot0_eef_pos"][2] = 0.0
                client = SimpleNamespace(get_server_metadata=lambda: metadata(method), infer=infer)
                ns["_websocket_client_policy"] = SimpleNamespace(WebsocketClientPolicy=lambda *_: client)
                args = ns["Args"](
                    task_suite_name=suite,
                    num_tasks=1,
                    num_trials_per_task=1,
                    init_state_start=3,
                    num_steps_wait=1,
                    expected_method=method,
                    stop_on_error=True,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    ns["eval_libero"](args)
                env.set_success_any_conditions.assert_called_once_with(db[key])
                folder = next(Path("rollouts/pi05").glob(method + "_*/*"))
                folders.append(folder)
                trajectory = read_json(next((folder / "trajectories").glob("*.json")))
                record = trajectory["inference_method"]
                self.assertTrue(trajectory["deviation"]["success"])
                self.assertFalse(trajectory["following"]["success"])
                self.assertTrue(trajectory["per_condition"][-1]["touched"])
                self.assertTrue(trajectory["per_condition"][-1]["success"])
                self.assertTrue(record["reach"])
                self.assertEqual(record["first_close_step"], 2)
                self.assertEqual(record["first_pick"], "wrong")
                self.assertEqual(record["picked_object"], subjects[-1])
                self.assertEqual([q["step"] for q in record["queries"]], [0, 5, 10])
                for index, call in enumerate(infer.call_args_list):
                    request = call.args[0]
                    self.assertEqual(
                        set(request),
                        {"observation/image", "observation/wrist_image", "observation/state", "prompt", "noise"},
                    )
                    np.testing.assert_array_equal(request["noise"], methods.query_noise(7, 0, 3, index))
                summary = read_json(folder / "metrics_summary.json")
                self.assertEqual(summary["pooled"]["deviation"]["successes"], 1)
                self.assertEqual(summary["grasp"]["pooled"]["first_pick"]["wrong"], 1)
            self.assertEqual(compare(folders)[0], suite)
            self.assertEqual(len(compare(folders, "macro")[1]), 2)
            path = next((folder / "trajectories").glob("*.json"))
            record["queries"][1]["noise_sha256"] = "0" * 64
            path.write_text(json.dumps(trajectory))
            with self.assertRaisesRegex(ValueError, "Different noise"):
                compare(folders)
            path.rename(path.with_suffix(".bak"))
            with self.assertRaisesRegex(ValueError, "Incomplete run"):
                compare(folders)


if __name__ == "__main__":
    unittest.main()
