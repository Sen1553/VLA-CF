"""Exercise the Jacobian CLI with real preference files and a known controller response."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.test_build_pick_preferences import write_source
from eval.test_replay_pick_guidance import ReplayEnv
from pick_scorer.data import PairIndex


class ProbeEnv(ReplayEnv):
    # Distinct step weights and off-axis terms catch column-order mistakes.
    response = np.array([[4., 1., 0.], [-1., 3., 1.], [0., 1., 2.]])

    def set_init_state(self, state):
        episode = int(state[0])
        self.restored.append(episode)
        self.positions, self.recorded = self.records[episode]
        return self._obs()

    def step(self, action):
        if self.t >= 0:
            original = self.recorded[self.t]
            np.testing.assert_array_equal(action[self.width:], original[self.width:])
            # ReplayEnv adds one copy of this delta. Add the remaining copies.
            self.delta += (self.t % 5) * (np.asarray(action[:3]) - original[:3])
        return super().step(action)

    def _obs(self):
        # The even component should cancel only when both signs are replayed.
        shift_mm = self.response @ self.delta + self.delta ** 2
        return {"robot0_eef_pos": self.positions[max(0, self.t)] + shift_mm / 1000.}


class JacobianReplayTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pref, self.work = self.root / "prefs", self.root / "calibration"
        self.records, self.restored, self.envs = {}, [], []
        self.width = 2
        self.force_mismatch = False

    def source(self, suite):
        source = self.root / (suite + ".hdf5")
        write_source(source)
        robot = "OnTheGroundPanda" if suite == "object" else "MountedPanda"
        controller = dict(type="OSC_POSE", robot_name=robot, kp=150, policy_freq=20)
        with h5py.File(source, "r+") as handle:
            handle.attrs["config_json"] = json.dumps(dict(
                task_suite_name="libero_cf_" + suite, num_steps_wait=2, max_steps=30, render_size=16))
            for name, group in handle["data"].items():
                episode = int(name.split("_")[1])
                self.records[episode] = group["obs/ee_pos"][:], group["actions"][:]
                init = np.asarray([episode, 2.], dtype="<f8")
                group.create_dataset("source_init_state", data=init)
                group.create_dataset("states", data=np.arange(16)[:, None])
                group.attrs.update(task_key="libero_cf_" + suite + "/01-fixture.bddl", env_seed=12,
                                   scene_id=suite, split_group_id=suite + "/init_" + str(episode // 2),
                                   control_freq=20, controller_config_json=json.dumps(controller),
                                   init_state_sha256=hashlib.sha256(init.tobytes()).hexdigest())
        return source

    def factory(self, group, config):
        env = ProbeEnv(group, config)
        env.robots[0].controller_config = json.loads(group.attrs["controller_config_json"])
        env.records, env.restored, env.width = self.records, self.restored, self.width
        if self.force_mismatch:
            env.offset = (1, 0)
        self.envs.append(env)
        return env

    def cli(self, command, *args):
        from eval.estimate_pick_jacobian import main

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main([command, "--work-dir", str(self.work), *args], env_factory=self.factory)

    def plan(self, *extra, suites=("object",)):
        first, *others = [self.source(suite) for suite in suites]
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(first, additional_hdf5_paths=tuple(others), output_dir=self.pref,
                                        train_fraction=.6, validation_fraction=.2))
        self.cli("plan", "--preferences-dir", str(self.pref), "--suites", *suites,
                 "--train-per-suite", "12", "--validation-per-suite", "3", "--phase", "all", *extra)

    def check_split(self, split):
        allowed = {int(w["trajectory_id"].split("_")[1]) for w in PairIndex(self.pref, split).windows.values()}
        self.assertTrue(self.restored)
        self.assertTrue(set(self.restored) <= allowed)
        self.assertTrue(all(env.closed for env in self.envs))
        self.restored.clear()

    def check_fit(self):
        self.cli("fit")
        self.assertTrue((self.work / "fit.json").is_file())
        with np.load(self.work / "jacobian.npz", allow_pickle=False) as result:
            expected = np.kron(np.arange(1, 6), ProbeEnv.response[:self.width, :self.width])
            np.testing.assert_allclose(result["J"], expected, atol=1e-7)

    def test_resume_fit_and_evaluate_on_separate_initial_states(self):
        self.plan()
        train = ("--split", "train")
        self.cli("replay", *train, "--validate-only")
        self.assertFalse(self.envs)
        self.cli("replay", *train, "--limit", "2")
        self.assertEqual(len(self.restored), 6)
        self.assertEqual(len(list((self.work / "cases/train/object").glob("*.json"))), 2)
        self.cli("replay", *train)
        self.assertEqual(len(self.restored), 36)
        self.check_split("train")
        self.cli("replay", *train)
        self.assertFalse(self.restored)
        self.check_fit()
        self.cli("replay", "--split", "validation")
        self.assertEqual(len(self.restored), 9)
        self.check_split("validation")
        self.cli("validate")
        result = json.loads((self.work / "validation.json").read_text(encoding="utf-8"))
        self.assertLess(result["overall"]["full"]["rmse_mm"], 1e-7)

    def test_multiple_xyz_probes_per_window(self):
        self.width = 3
        self.plan("--directions", "2", "--axes", "xyz")
        self.cli("replay", "--split", "train")
        self.check_split("train")
        self.check_fit()

    def test_suite_filter_and_retry_of_skipped_window(self):
        self.plan(suites=("object", "ood", "spatial"))
        plan = json.loads((self.work / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual({c["config"]["robot_name"] for c in plan["controllers_by_task"].values()},
                         {"MountedPanda", "OnTheGroundPanda"})
        self.assertEqual(len({r["window_id"] for r in plan["windows"]}), 45)
        options = ("--split", "train", "--suite", "spatial", "--limit", "1")
        self.force_mismatch = True
        self.cli("replay", *options)
        cases = list((self.work / "cases").rglob("*.json"))
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].parent.name, "spatial")
        self.assertEqual(json.loads(cases[0].read_text(encoding="utf-8"))["status"], "skipped")
        self.force_mismatch = False
        self.cli("replay", *options, "--retry-skipped")
        self.assertEqual(json.loads(cases[0].read_text(encoding="utf-8"))["status"], "complete")
        with self.assertRaisesRegex(ValueError, "pending"):
            self.cli("fit")
        self.cli("replay", "--split", "train")
        self.check_fit()
        self.cli("replay", "--split", "validation")
        self.cli("validate")
        report = json.loads((self.work / "validation.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report["by_suite"]), {"object", "ood", "spatial"})
        self.assertEqual(report["overall"]["full"]["count"], 9)
        for metrics in report["by_suite"].values():
            self.assertEqual(metrics["full"]["count"], 3)
            self.assertLess(metrics["full"]["rmse_mm"], 1e-7)
            self.assertGreater(metrics["weighted"]["rmse_mm"], 1e-7)
        # Validation must fail if artifacts from another run replace a fitted model.
        with (self.work / "jacobian.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.cli("validate")

    def test_strict_mode_reports_mount_difference(self):
        with self.assertRaisesRegex(ValueError, "config.robot_name.*OnTheGroundPanda.*MountedPanda"):
            self.plan("--controller-compatibility", "strict", suites=("object", "ood"))
        self.assertFalse((self.work / "plan.json").exists())

    def test_mount_exception_does_not_hide_controller_changes(self):
        from eval.pick_jacobian_replay import _check_controller

        config = dict(type="OSC_POSE", robot_name="OnTheGroundPanda", kp=150, output_max=[.05] * 3)
        expected = dict(control_freq=20, config=config)
        other = dict(config, robot_name="MountedPanda")
        for field, value in (("kp", 100), ("output_max", [.1] * 3), ("robot_name", "Other"),
                             ("type", "OSC_POSITION"), ("extra", None)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "config." + field):
                _check_controller(expected, dict(control_freq=20, config={**other, field: value}),
                                  "panda-mounts", "wid")
        with self.assertRaisesRegex(ValueError, "control_freq: 20 -> 10"):
            _check_controller(expected, dict(control_freq=10, config=other), "panda-mounts", "wid")

    def test_exact_replay_and_legacy_plan(self):
        from eval.pick_jacobian_replay import _save, load_plan

        self.plan()
        plan = load_plan(self.work)
        controller = next(iter(plan["controllers_by_task"].values()))
        controller["config"]["robot_name"] = "MountedPanda"
        _save(self.work / "plan.json", plan)
        with self.assertRaisesRegex(ValueError, "config.robot_name"):
            self.cli("replay", "--split", "train", "--validate-only")
        controller["config"]["robot_name"] = "OnTheGroundPanda"
        plan["schema"] = "pick_jacobian_v1"
        plan["controller"] = controller
        del plan["controllers_by_task"], plan["settings"]["controller_compatibility"]
        _save(self.work / "plan.json", plan)
        self.cli("replay", "--split", "train")
        self.check_fit()

    def test_boundaries_and_draw_reproducibility(self):
        from eval.pick_jacobian_replay import _probe

        settings = dict(axes="xy", xyz_limit=1., seed=7, directions=2, step_norm=.05)
        original = np.zeros((5, 7))
        original[:, 6] = -1.02
        d = _probe(original, settings, "test")
        np.testing.assert_array_equal(d, _probe(original, settings, "test"))
        np.testing.assert_allclose(np.linalg.norm(d, axis=(1, 2)), [.05, .05])
        self.assertFalse(np.array_equal(d[0], d[1]))
        original[0, 0] = 1.
        self.assertIsNone(_probe(original, settings, "test"))
        original[0, 0], original[1, 2] = 0., -1.01
        self.assertIsNone(_probe(original, settings, "test"))

    def test_changed_source_rejected_before_simulation(self):
        self.plan()
        with h5py.File(self.root / "object.hdf5", "r+") as h:
            h["data/demo_0/actions"][0, 0] += .01
        with self.assertRaisesRegex(ValueError, "HDF5 differs"):
            self.cli("replay", "--split", "train")
        self.assertFalse(self.envs)

    def test_test_split_is_not_available_for_calibration(self):
        self.plan()
        with self.assertRaises(SystemExit) as err:
            self.cli("replay", "--split", "test")
        self.assertEqual(err.exception.code, 2)
        self.assertFalse(self.envs)


if __name__ == "__main__":
    unittest.main()
