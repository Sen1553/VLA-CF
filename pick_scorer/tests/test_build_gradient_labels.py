"""Check per-match supervision against executed windows and known joint responses."""

import contextlib
import io
import json
from types import SimpleNamespace
import unittest

import h5py
import numpy as np

from eval import test_estimate_pick_jacobian as calibration
from eval.pick_preference_dataset import PreferenceDataset
from pick_scorer import build_gradient_labels as labels
from pick_scorer.common import file_sha256
from pick_scorer.data import PairIndex


class BuildGradientLabelsTest(unittest.TestCase):
    def setUp(self):
        f = self.fixture = calibration.JacobianReplayTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.plan()
        f.cli("replay", "--split", "train")
        f.check_fit()
        self.output = f.root / "labels.npz"

    def build(self, *flags):
        f = self.fixture
        with contextlib.redirect_stdout(io.StringIO()):
            return labels.main(["--preferences-dir", str(f.pref), "--work-dir", str(f.work),
                                "--output", str(self.output), *flags])

    def test_targets_for_both_sides_use_their_own_window(self):
        f = self.fixture
        before = file_sha256(f.root / "object.hdf5")
        self.build()
        self.assertEqual(before, file_sha256(f.root / "object.hdf5"))
        with self.assertRaises(FileExistsError):
            self.build()
        dataset = PreferenceDataset(f.pref)
        indices = {split: PairIndex(f.pref, split) for split in ("train", "validation")}
        with np.load(self.output, allow_pickle=False) as data:
            meta = json.loads(data["metadata_json"].item())
            self.assertEqual(meta["splits"], ["train", "validation"])
            self.assertEqual(meta["method"], "full")
            self.assertEqual(meta["schema"], "pick_gradient_labels_v1")
            self.assertEqual(meta["axes"], "xy")
            self.assertEqual(meta["units"], "raw_command")
            self.assertEqual(set(data["splits"]), set(indices))
            expected = sorted(m for index in indices.values() for m in index.matches)
            self.assertEqual(list(data["match_ids"]), expected)
            self.assertTrue(data["valid"].all())
            actions, directions = data["actions"], data["directions"]
            self.assertEqual(actions.dtype, np.float32)
            self.assertEqual(directions.shape, (len(expected), 5, 2))
            self.assertEqual(directions.dtype, np.float32)
            # Fixture dynamics have unequal step gains and cross-axis terms.
            matrix = np.kron(np.arange(1, 6), calibration.ProbeEnv.response[:2, :2])
            goals = {"milk_1": [0., 0.], "ketchup_1": [.4, 0.], "salad_dressing_1": [.7, .3]}
            self.assertTrue(any(r["pair_type"] == "cross_trajectory" for r in indices["train"].pair_rows))
            for i, (mid, wid, split) in enumerate(zip(expected, data["window_ids"], data["splits"])):
                index = indices[split]
                match = index.matches[mid]
                self.assertEqual(wid, match["window_id"])
                window = index.windows[wid]
                episode = int(window["trajectory_id"].split("_")[1])
                end = window["window_start"] + 5
                goal = goals[match["scoring_object_id"]]
                d = matrix.T @ (goal - f.records[episode][0][end, :2])
                np.testing.assert_allclose(directions[i].ravel(), d / np.linalg.norm(d), atol=1e-7)
                executed = dataset.load_match(mid)["inputs"]["actions"]
                np.testing.assert_array_equal(actions[i], executed.astype(np.float32))

    def test_explicit_test_and_masks_preserve_indices(self):
        metadata = self.build("--splits", "test", "--method", "uniform", "--min-distance-mm", "200")
        self.assertEqual(metadata["splits"], ["test"])
        with np.load(self.output, allow_pickle=False) as data:
            valid = data["valid"]
            self.assertTrue(valid.any() and not valid.all())
            self.assertEqual(set(data["skip_reasons"][~valid]), {"short_distance"})
            self.assertEqual(set(data["splits"]), {"test"})
            directions = data["directions"]
            np.testing.assert_array_equal(directions[~valid], 0.)
            np.testing.assert_array_equal(directions[valid, 0], directions[valid, -1])
            np.testing.assert_allclose(np.linalg.norm(directions[valid], axis=(1, 2)), 1., atol=1e-6)

    def test_guard_against_modified_sources(self):
        with h5py.File(self.fixture.root / "object.hdf5", "r+") as h:
            h["data/demo_0/obs/ee_pos"][5, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "HDF5 differs"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_held_out_task_must_retain_action_semantics(self):
        plan = labels.calibration.load_plan(self.fixture.work)
        group = SimpleNamespace(attrs={"control_freq": 20, "controller_config_json": json.dumps(
            dict(type="OSC_POSE", robot_name="MountedPanda", kp=150, policy_freq=20))})
        labels._verify_controller(plan, "libero_cf_spatial/10-held-out.bddl", group)
        group.attrs["control_freq"] = 10
        with self.assertRaisesRegex(ValueError, "control_freq"):
            labels._verify_controller(plan, "libero_cf_spatial/10-held-out.bddl", group)

    def test_window_geometry_at_start_and_masked_contact(self):
        index = PairIndex(self.fixture.pref, "train")
        window = next(iter(index.windows.values()))
        with h5py.File(self.fixture.root / "object.hdf5", "r+") as h:
            group = h["data/" + window["trajectory_id"]]
            t = window["window_start"]
            group["label_evidence/object_positions"][t, 0, 0] = .789
            group["label_evidence/grasp_contact"][t + 5, 0] = True
            names = [name.decode() for name in group["object_names"][:]]
            _, goals, end, reason = labels._window(group, window, 15, names, False, "approach", 1.)
            self.assertEqual(goals["milk_1"][0], .789)
            np.testing.assert_array_equal(end, group["obs/ee_pos"][t + 5])
            self.assertEqual(reason, "close_or_contact")


class PhaseTest(unittest.TestCase):
    def test_swap_phase_has_priority_over_cross(self):
        pairs = [
            dict(pair_type="cross_trajectory", positive_window_id="a", negative_window_id="b",
                 sampling={"near": True}),
            dict(pair_type="instruction_swap", positive_window_id="a", negative_window_id="a",
                 sampling={"near": False}),
        ]
        self.assertEqual(labels._near_windows(SimpleNamespace(pair_rows=pairs)), {"a": False, "b": True})


if __name__ == "__main__":
    unittest.main()
