"""Exercise the collector entrypoint with fake services and real HDF5 I/O.

No LIBERO, robosuite, renderer, or model-server imports are required.
"""

from contextlib import ExitStack
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

import eval as eval_package
from eval import collect_pick_data as collector


class ControlEnvResetTest(unittest.TestCase):
    def test_only_randomization_errors_are_retried_and_attempts_are_bounded(self):
        class RandomizationError(Exception):
            pass

        # Load the real wrapper without starting a renderer or importing MuJoCo.
        modules = {}
        for name in ("robosuite", "robosuite.utils", "robosuite.utils.errors", "matplotlib",
                     "matplotlib.cm", "libero", "libero.libero", "libero.libero.envs",
                     "libero.libero.envs.bddl_utils"):
            modules[name] = ModuleType(name)
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(modules[parent], child, modules[name])
        modules["robosuite.utils.errors"].RandomizationError = RandomizationError
        path = Path(__file__).resolve().parents[1] / "libero/libero/envs/env_wrapper.py"
        spec = importlib.util.spec_from_file_location("test_wrapper", path)
        wrapper = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(wrapper)
        reset = Mock(side_effect=[RandomizationError(), "ok"])
        control = SimpleNamespace(env=SimpleNamespace(reset=reset))
        self.assertEqual(wrapper.ControlEnv.reset(control), "ok")
        for exc, attempts in ((RandomizationError, 10), (RuntimeError, 1), (KeyboardInterrupt, 1)):
            reset.reset_mock()
            # A final success makes a regression fail promptly instead of hanging the test.
            reset.side_effect = [exc()] * attempts + ["unexpected success"]
            with self.assertRaises(exc):
                wrapper.ControlEnv.reset(control)
            self.assertEqual(reset.call_count, attempts)


class EntryEnv:
    """Small wrapper-shaped environment consumed by the real SimulatorReader."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.env = self
        self.control_freq = 20
        self.objects_dict = {name: SimpleNamespace(name=name) for name in
                             ("milk_1", "ketchup_1", "basket_1")}
        self.obj_body_id = {name: i for i, name in enumerate(self.objects_dict)}
        self.sim = SimpleNamespace(
            model=SimpleNamespace(get_xml=lambda: "<mujoco model='entrypoint-test'/>"),
            data=SimpleNamespace(body_xpos=np.zeros((3, 3)),
                                 body_xquat=np.tile([1., 0., 0., 0.], (3, 1)), time=0.))
        self.gripper = object()
        self.robots = [SimpleNamespace(gripper=self.gripper, controller_config={
            "type": "OSC_POSE", "kp": np.asarray([150., 150., 150.]),
            "sim": self.sim, "policy_freq": np.int64(20),
        })]
        self.seeds = []
        self.initial_states = []
        self.reset_count = 0
        self.closed = False
        self.step_index = 0
        self.initial_id = 0

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        self.reset_count += 1
        self.step_index = 0
        return self._observe()

    def set_init_state(self, state):
        self.initial_states.append(np.asarray(state).copy())
        self.initial_id = int(state[0])
        return self._observe()

    def _observe(self):
        self.sim.data.time = self.step_index / self.control_freq
        self.sim.data.body_xpos[:] = [[0., 0., .5], [.1, 0., .5], [.2, 0., .5]]
        if self.step_index >= 2:  # One warmup step, then lift on policy actions.
            self.sim.data.body_xpos[self.obj_body_id[self.picked_name], 2] += .06
        pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3) + self.step_index
        return {
            "agentview_image": pixels,
            "robot0_eye_in_hand_image": pixels + 20,
            "robot0_eef_pos": np.asarray([.05, 0., .60]),
            "robot0_eef_quat": np.asarray([0., 0., 0., 1.]),
            "robot0_gripper_qpos": np.asarray([.02, .02]),
            "robot0_joint_pos": np.arange(7, dtype=float) + self.step_index,
        }

    @property
    def picked_name(self):
        return "milk_1" if self.initial_id == 0 else "ketchup_1"

    def _check_grasp(self, gripper, object_geoms):
        assert gripper is self.gripper
        assert object_geoms is self.objects_dict[object_geoms.name]
        return self.step_index >= 2 and object_geoms.name == self.picked_name

    def get_sim_state(self):
        return np.asarray([self.sim.data.time, self.initial_id, self.step_index], dtype=float)

    def step(self, action):
        assert np.asarray(action).shape == (7,)
        self.step_index += 1
        return self._observe(), 0., False, {}

    def close(self):
        self.closed = True


class EntryClient:
    def __init__(self, host, port, fail_query=None):
        self.host = host
        self.port = port
        self.fail_query = fail_query
        self.reset_count = 0
        self.queries = []
        self.metadata = {"model_type": "pi05", "policy_mode": "normal",
                         "input_modality": "vision_language", "sample_steps": np.int64(10)}

    def get_server_metadata(self):
        return self.metadata

    def reset(self):
        self.reset_count += 1

    def infer(self, observation):
        self.queries.append(observation)
        if len(self.queries) == self.fail_query:
            raise RuntimeError("entrypoint fake inference failure")
        return {"actions": np.arange(28, dtype=float).reshape(4, 7) / 100}


class EntryHarness:
    """A complete fake main_cf import boundary; collector itself stays real."""

    def __init__(self, root, fail_query=None):
        self.root = root
        self.environments = []
        self.clients = []
        self.states = np.asarray([[i, 10 + i, 20 + i] for i in range(3)], dtype=float)
        self.tasks = [SimpleNamespace(
            name="task_{}".format(i), language="pick up the milk",
            problem_folder="libero_cf_object", bddl_file="task_{}.bddl".format(i),
            init_states_file="task_{}.pruned_init".format(i)) for i in range(2)]
        self.specs = {}
        self.conditions = {}
        for i, task in enumerate(self.tasks):
            key = task.problem_folder + "/" + task.bddl_file
            self.conditions[key] = ["in milk_1 basket_1_region", "in ketchup_1 basket_1_region"]
            self.specs[key] = {
                "following_condition": self.conditions[key][0], "conditions": self.conditions[key],
                "original_training": {"suite": "libero_object", "task": "source_{}".format(i),
                                      "condition": self.conditions[key][1]},
            }
            path = root / "bddl_files" / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("(define (problem task_{}))".format(i), encoding="utf-8")
        self.suite = SimpleNamespace(name="libero_cf_object", n_tasks=2,
            get_task=Mock(side_effect=lambda i: self.tasks[i]),
            get_task_init_states=Mock(return_value=self.states))
        self.suite_factory = Mock(return_value=self.suite)
        self.main = ModuleType("eval.main_cf")
        self.main.benchmark = SimpleNamespace(get_benchmark_dict=Mock(
            return_value={"libero-cf-object": self.suite_factory}))
        self.main.get_libero_path = lambda kind: str(root / kind)
        self.main._load_custom_conditions_db = Mock(return_value=self.conditions)
        self.main._task_metrics = SimpleNamespace(load_task_metadata=Mock(return_value=self.specs))
        self.main._resolve_policy_mode = Mock(return_value="normal")
        self.main._resolve_input_modality = Mock(return_value="vision_language")
        self.main._resolve_model_name = Mock(return_value="pi05")

        def client_factory(host, port):
            client = EntryClient(host, port, fail_query=fail_query)
            self.clients.append(client)
            return client

        def env_factory(**kwargs):
            env = EntryEnv(**kwargs)
            self.environments.append(env)
            return env

        def resize(image, height, width):
            assert image.shape[:2] == (height, width)
            return image.copy()

        self.main._websocket_client_policy = SimpleNamespace(WebsocketClientPolicy=client_factory)
        self.main.OffScreenRenderEnv = env_factory
        self.main.image_tools = SimpleNamespace(resize_with_pad=resize,
                                               convert_to_uint8=lambda image: image.astype(np.uint8))
        self.main._quat2axisangle = lambda quat: np.zeros(3)

    def run(self, args):
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"eval.main_cf": self.main}))
            stack.enter_context(patch.object(eval_package, "main_cf", self.main, create=True))
            stack.enter_context(patch.object(collector.logging, "exception"))
            collector.collect_pick_data(args)


class CollectEntrypointTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "out" / "collection.hdf5"
        self.harness = EntryHarness(self.root)
        self.args = collector.Args(
            task_suite_name="libero-cf-object", task_ids=(1,), init_state_ids=(2, 0),
            repeats_per_init=2, num_steps_wait=1, stable_steps=2, max_steps=6,
            resize_size=2, render_size=2, replan_steps=2, output_path=self.path,
            host="fake-server", port=8123, seed=31,
            expected_modality="vision_language", expected_policy_mode="normal")

    def test_low_load_linux_checks_ignore_driver_flags_but_stop_on_oops_or_low_ram(self):
        taint = self.root / "sys/kernel/tainted"
        taint.parent.mkdir(parents=True)
        taint.write_text(str(1 | 4096 | 8192))
        info = self.root / "meminfo"
        info.write_text("MemTotal: 131072000 kB\nMemAvailable: 8388608 kB\n")
        with patch.object(sys, "platform", "linux"):
            collector._check_linux_host(self.root)
            taint.write_text(str(1 | 128))
            with self.assertRaisesRegex(RuntimeError, "Oops"):
                collector._check_linux_host(self.root)
            taint.write_text("0")
            info.write_text("MemTotal: 131072000 kB\nMemAvailable: 8388607 kB\n")
            with self.assertRaisesRegex(RuntimeError, "Low system memory"):
                collector._check_linux_host(self.root)

    def test_low_load_preflight_before_connecting_or_creating_output(self):
        with patch.object(collector, "_check_linux_host", side_effect=RuntimeError("unhealthy")):
            with self.assertRaisesRegex(RuntimeError, "unhealthy"):
                self.harness.run(dataclasses.replace(self.args, low_load=True))
        self.assertFalse(self.path.exists())
        self.assertFalse(self.harness.clients)

    def test_low_load_pauses_per_query_without_extra_steps(self):
        with patch.object(collector, "_check_linux_host"), patch.object(collector.time, "sleep") as sleep:
            self.harness.run(dataclasses.replace(self.args, low_load=True))
        self.assertEqual(sleep.call_count, 4)
        self.assertEqual(len(self.harness.clients[0].queries), 4)
        with h5py.File(self.path, "r") as handle:
            self.assertEqual(handle.attrs["run_status"], "complete")
            for group in handle["data"].values():
                self.assertEqual(group.attrs["num_samples"], 2)
                self.assertEqual(group.attrs["end_reason"], "pick_complete")
                np.testing.assert_array_equal(group["states"][:, 2], [1, 2, 3])

    def test_low_load_stops_between_queries_and_commits_prefix(self):
        def check():
            if self.harness.clients and self.harness.clients[0].queries:
                raise RuntimeError("low memory")

        args = dataclasses.replace(self.args, low_load=True, replan_steps=1)
        with patch.object(collector, "_check_linux_host", side_effect=check), patch.object(collector.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "low memory"):
                self.harness.run(args)
        self.assertTrue(self.harness.environments[0].closed)
        self.assertEqual(len(self.harness.clients[0].queries), 1)
        with h5py.File(self.path, "r") as handle:
            self.assertEqual(handle.attrs["run_status"], "interrupted_or_error")
            self.assertEqual(len(handle["data"]), 1)
            group = handle["data/demo_0"]
            self.assertEqual(group.attrs["end_reason"], "error")
            self.assertEqual(group["actions"].shape, (1, 7))
            self.assertEqual(group["image"].shape[0], 2)

    def test_paired_guidance_noise_matches_across_prompts_and_distinguishes_repeats(self):
        prompts = {"milk_1": "pick up the milk", "ketchup_1": "pick up the ketchup"}
        meta = dict(guidance_rng="per_query_v1", scene_id="libero_object/source_1", guidance_prompts=prompts)
        keys = []
        with patch.object(EntryClient, "get_server_metadata", return_value=meta):
            with self.assertRaisesRegex(ValueError, "replan_steps"):
                self.harness.run(self.args)
            for obj, prompt in prompts.items():
                path = self.path.with_name(obj + ".hdf5")
                self.harness.run(dataclasses.replace(self.args, output_path=path, replan_steps=5,
                                                     prompt_override=prompt, requested_object_id=obj))
                queries = self.harness.clients[-1].queries
                keys.append([row["guidance_query_key"] for row in queries])
                with h5py.File(path, "r") as handle:
                    self.assertTrue(handle.attrs["policy_rng_recorded"])
                    for i, k in enumerate(keys[-1]):
                        group = handle["data/demo_{}".format(i)]
                        self.assertEqual(group["policy_queries/query_000000"].attrs["guidance_query_key"], k)
                        self.assertNotEqual(collector._guidance_query_key(group, 5), k)
        self.assertEqual(len(set(keys[0])), 4)
        self.assertEqual(keys[0], keys[1])

    def test_direct_guidance_needs_only_the_given_prompt_and_observation(self):
        meta = dict(guidance_rng="per_query_v1", guidance="direct_xyz", scene_id=None)
        args = dataclasses.replace(self.args, replan_steps=5, prompt_override="please lift the milk",
                                   requested_object_id="milk_1")
        with patch.object(EntryClient, "get_server_metadata", return_value=meta):
            self.harness.run(args)
            for request in self.harness.clients[-1].queries:
                self.assertEqual(request["prompt"], "please lift the milk")
                self.assertEqual(set(request), {"observation/image", "observation/wrist_image",
                                                "observation/state", "prompt", "guidance_query_key"})
            meta["scene_id"] = "other"
            with self.assertRaisesRegex(ValueError, "scene"):
                self.harness.run(args)

    def test_two_initial_states_two_repeats_metadata_and_exclusive_output(self):
        with patch.object(collector, "_save_episode_video") as export_video:
            self.harness.run(self.args)
        export_video.assert_not_called()
        self.assertFalse(self.path.with_name("collection_videos").exists())
        env, = self.harness.environments
        client, = self.harness.clients
        self.assertTrue(env.closed)
        self.assertEqual(env.reset_count, 4)
        self.assertEqual(env.seeds, [31] * 4)
        self.assertEqual(client.reset_count, 4)
        self.assertEqual((client.host, client.port), ("fake-server", 8123))
        self.assertEqual([int(state[0]) for state in env.initial_states], [2, 2, 0, 0])
        self.harness.suite.get_task.assert_called_once_with(1)
        self.harness.suite.get_task_init_states.assert_called_once_with(1)
        self.harness.main._load_custom_conditions_db.assert_called_once_with("libero_cf_object")
        self.harness.main._task_metrics.load_task_metadata.assert_called_once_with(
            self.root / "conditions", "libero_cf_object", self.harness.conditions)
        self.harness.main._resolve_policy_mode.assert_called_once_with(client.metadata, "normal")
        self.harness.main._resolve_input_modality.assert_called_once_with(client.metadata, "vision_language")
        self.assertEqual(env.kwargs["horizon"], 8)

        with h5py.File(self.path, "r") as handle:
            self.assertEqual(handle.attrs["run_status"], "complete")
            self.assertEqual(handle.attrs["suite"], "libero_cf_object")
            self.assertEqual(handle.attrs["model_name"], "pi05")
            self.assertEqual(json.loads(handle.attrs["summary_json"]), {"pick_complete": 4})
            self.assertEqual(json.loads(handle.attrs["config_json"])["task_suite_name"], "libero_cf_object")
            self.assertEqual(json.loads(handle.attrs["server_metadata_json"])["sample_steps"], 10)
            self.assertEqual(handle["data"].attrs["num_demos"], 4)
            self.assertEqual(handle["data"].attrs["total"], 8)
            groups = [handle["data/demo_{}".format(i)] for i in range(4)]
            self.assertEqual([g.attrs["init_state_id"] for g in groups], [2, 2, 0, 0])
            self.assertEqual([g.attrs["repeat_id"] for g in groups], [0, 1, 0, 1])
            self.assertEqual([g.attrs["pick_matches_prompt"] for g in groups], [0, 0, 1, 1])
            self.assertEqual(groups[0].attrs["split_group_id"], groups[1].attrs["split_group_id"])
            self.assertNotEqual(groups[0].attrs["split_group_id"], groups[2].attrs["split_group_id"])
            for group in groups:
                self.assertEqual(group.attrs["task_id"], 1)
                self.assertEqual(group.attrs["scene_id"], "libero_object/source_1")
                self.assertEqual(group.attrs["collection_prompt"], "pick up the milk")
                self.assertEqual(group.attrs["requested_object_id"], "milk_1")
                self.assertEqual(group.attrs["control_freq"], 20)
                config = json.loads(group.attrs["controller_config_json"])
                self.assertNotIn("sim", config)
                self.assertEqual(config["type"], "OSC_POSE")
                self.assertEqual(config["kp"], [150.] * 3)
                self.assertEqual(config["policy_freq"], 20)
                self.assertEqual(group.attrs["model_file"], "<mujoco model='entrypoint-test'/>")
                source = self.harness.states[group.attrs["init_state_id"]]
                np.testing.assert_array_equal(group["source_init_state"][:], source)
                self.assertEqual(group.attrs["init_state_sha256"],
                                 hashlib.sha256(source.astype("<f8").tobytes()).hexdigest())
                self.assertEqual(group.attrs["bddl_sha256"], hashlib.sha256(
                    group.attrs["bddl_file_content"].encode("utf-8")).hexdigest())
                self.assertEqual(group["actions"].shape, (2, 7))
                self.assertEqual(group["state"].shape, (3, 8))
                self.assertEqual(group["robot_states"].shape, (3, 9))
                np.testing.assert_array_equal(group["states"][:, 2], [1, 2, 3])
                np.testing.assert_array_equal(group["image"][0],
                    (np.arange(12, dtype=np.uint8).reshape(2, 2, 3) + 1)[::-1, ::-1])
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.harness.run(self.args)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(len(self.harness.environments), 1)

    def test_contiguous_initial_state_selection(self):
        args = dataclasses.replace(self.args, init_state_ids=(), init_state_start=1,
                                   num_init_states=2, repeats_per_init=1)
        self.harness.run(args)
        env, = self.harness.environments
        self.assertEqual([int(state[0]) for state in env.initial_states], [1, 2])
        self.assertTrue(env.closed)
        with h5py.File(self.path, "r") as handle:
            self.assertEqual(handle["data"].attrs["num_demos"], 2)
            self.assertEqual(handle["data"].attrs["total"], 4)

    def test_invalid_initial_state_fails_before_environment_or_output(self):
        with self.assertRaises(ValueError):
            self.harness.run(dataclasses.replace(self.args, init_state_ids=(3,)))
        self.assertFalse(self.path.exists())
        self.assertEqual(self.harness.clients, [])
        self.assertEqual(self.harness.environments, [])

    def test_stop_on_error_flushes_committed_prefix_and_closes_environment(self):
        self.harness = EntryHarness(self.root, fail_query=2)
        args = dataclasses.replace(self.args, replan_steps=1, stop_on_error=True)
        with self.assertRaisesRegex(RuntimeError, "entrypoint fake inference failure"):
            self.harness.run(args)
        env, = self.harness.environments
        self.assertTrue(env.closed)
        self.assertEqual(env.reset_count, 1)
        with h5py.File(self.path, "r") as handle:
            self.assertEqual(handle.attrs["run_status"], "interrupted_or_error")
            self.assertEqual(json.loads(handle.attrs["summary_json"]), {"error": 1})
            self.assertEqual(handle["data"].attrs["num_demos"], 1)
            self.assertEqual(handle["data"].attrs["total"], 1)
            group = handle["data/demo_0"]
            self.assertEqual(group.attrs["status"], "error")
            self.assertEqual(group.attrs["end_reason"], "error")
            self.assertFalse(group.attrs["pick_valid"])
            self.assertEqual(group.attrs["num_samples"], 1)
            self.assertEqual(group.attrs["num_observations"], 2)
            self.assertEqual(group["actions"].shape, (1, 7))
            self.assertEqual(group["image"].shape, (2, 2, 2, 3))
            self.assertEqual(group["policy_queries/query_000000"].attrs["executed_steps"], 1)
            self.assertIn("entrypoint fake inference failure", group.attrs["error"])

    def test_video_export_creates_one_readable_main_view_mp4_per_episode(self):
        import imageio.v2 as imageio

        self.harness.run(dataclasses.replace(self.args, save_video=True))
        video_dir = self.path.with_name("collection_videos")
        self.assertEqual(sorted(p.name for p in video_dir.iterdir()),
                         ["demo_{}.mp4".format(i) for i in range(4)])
        with h5py.File(self.path, "r") as handle:
            for i in range(4):
                group = handle["data/demo_{}".format(i)]
                with imageio.get_reader(str(video_dir / "demo_{}.mp4".format(i))) as video:
                    self.assertEqual(video.get_meta_data()["fps"], group.attrs["control_freq"])
                    frames = list(iter(video))
                self.assertEqual(len(frames), group.attrs["num_observations"])
                self.assertEqual(frames[0].shape, group["image"][0].shape)
                # H.264 is lossy: allow a small pixel error, but reject the wrist
                # view (which is deliberately 20 intensity levels brighter).
                for index, frame in enumerate(frames):
                    delta = np.abs(frame.astype(float) - group["image"][index].astype(float))
                    self.assertLess(delta.mean(), 8)

    def test_video_encoder_failures_do_not_change_outcomes_or_stop_later_episodes(self):
        for failing_operation in ("append", "close"):
            with self.subTest(failing_operation=failing_operation):
                harness = EntryHarness(self.root)
                path = self.root / (failing_operation + ".hdf5")
                args = dataclasses.replace(self.args, save_video=True, output_path=path)

                class BrokenVideo:
                    def __enter__(self):
                        return self

                    def append_data(self, frame):
                        if failing_operation == "append":
                            raise RuntimeError("fake encoding failure")

                    def __exit__(self, exc_type, exc, traceback):
                        if failing_operation == "close":
                            raise RuntimeError("fake close failure")

                def broken_writer(filename, **kwargs):
                    Path(filename).write_bytes(b"incomplete video")
                    return BrokenVideo()

                with patch("imageio.v2.get_writer", side_effect=broken_writer) as encoder:
                    harness.run(args)
                self.assertEqual(encoder.call_count, 4)
                self.assertEqual(list(path.with_name(path.stem + "_videos").iterdir()), [])
                with h5py.File(path, "r") as handle:
                    self.assertEqual(handle.attrs["run_status"], "complete")
                    self.assertEqual(json.loads(handle.attrs["summary_json"]), {"pick_complete": 4})
                    for group in handle["data"].values():
                        self.assertTrue(group.attrs["pick_valid"])
                        self.assertEqual(group["image"].shape[0], 3)

    def test_video_exports_error_prefix_without_masking_rollout_exception(self):
        import imageio.v2 as imageio

        harness = EntryHarness(self.root, fail_query=2)
        args = dataclasses.replace(self.args, save_video=True, stop_on_error=True, replan_steps=1)
        with self.assertRaisesRegex(RuntimeError, "entrypoint fake inference failure"):
            harness.run(args)
        video_path = self.path.with_name("collection_videos") / "demo_0.mp4"
        with imageio.get_reader(str(video_path)) as video:
            self.assertEqual(len(list(iter(video))), 2)
        with h5py.File(self.path, "r") as handle:
            self.assertEqual(handle["data/demo_0"].attrs["end_reason"], "error")
            self.assertEqual(handle.attrs["run_status"], "interrupted_or_error")
        self.assertTrue(harness.environments[0].closed)

    def test_zero_observation_episode_does_not_create_video(self):
        path = self.root / "empty.hdf5"
        video_dir = self.root / "empty_videos"
        with h5py.File(path, "w") as handle:
            group = handle.create_group("data/demo_0")
            group.attrs["num_observations"] = 0
            collector._save_episode_video(group, video_dir)
        self.assertFalse(video_dir.exists())


if __name__ == "__main__":
    unittest.main()
