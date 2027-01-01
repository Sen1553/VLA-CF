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
from pick_scorer.alignment import GradientLabels, evaluate_alignment, format_alignment, validate_distractors
from pick_scorer.common import file_sha256, preference_fingerprint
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
            self.assertNotIn("distractor_directions", data.files)
            self.assertNotIn("include_distractors", meta["settings"])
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
        cache = SimpleNamespace(fingerprint=preference_fingerprint(f.pref), horizon=5)
        with self.assertRaisesRegex(ValueError, "--include-distractors"):
            GradientLabels(self.output, cache, include_distractors=True)

    def test_all_legal_distractors_use_own_endpoint_and_exclude_instruction_target(self):
        f = self.fixture
        meta = self.build("--include-distractors", "--splits", "train")
        index = PairIndex(f.pref, "train")
        self.assertEqual(meta["counts"]["train"]["with_valid_distractors"], len(index.matches))
        cache = SimpleNamespace(fingerprint=preference_fingerprint(f.pref), horizon=5,
                                require_index=lambda index: None, path=f.root / "cache.h5")
        with np.load(self.output, allow_pickle=False) as data, h5py.File(cache.path, "w") as handle:
            cache.match_ids = data["match_ids"].tolist()
            handle.create_dataset("actions", data=data["actions"])
        plain = GradientLabels(self.output, cache)
        batch = {}
        plain.attach(batch, cache.match_ids)
        self.assertEqual(set(batch), {"gradient_target", "gradient_mask"})
        rich = GradientLabels(self.output, cache, include_distractors=True)
        rich.require_index(index, cache)
        rich.attach(batch, cache.match_ids)
        self.assertEqual(batch["gradient_distractors"].shape, (len(index.matches), 5, 5, 2))
        self.assertEqual(batch["gradient_distractors"].dtype, np.float32)
        self.assertEqual(batch["gradient_distractor_mask"].dtype, np.bool_)
        matrix = np.kron(np.arange(1, 6), calibration.ProbeEnv.response[:2, :2])
        goals = {"milk_1": [0., 0.], "ketchup_1": [.4, 0.], "salad_dressing_1": [.7, .3]}
        self.assertEqual({m["match_label"] for m in index.matches.values()}, {0, 1})
        for i, mid in enumerate(cache.match_ids):
            match = index.matches[mid]
            window = index.windows[match["window_id"]]
            episode = int(window["trajectory_id"].split("_")[1])
            endpoint = f.records[episode][0][window["window_start"] + 5, :2]
            ids = rich.distractor_ids[i]
            self.assertEqual(set(ids[:2]), set(goals) - {match["scoring_object_id"]})
            self.assertEqual(list(ids[2:]), [""] * 3)
            np.testing.assert_array_equal(batch["gradient_distractor_mask"][i], [1, 1, 0, 0, 0])
            np.testing.assert_array_equal(batch["gradient_distractors"][i, 2:], 0.)
            for slot, name in enumerate(ids[:2]):
                direction = matrix.T @ (goals[name] - endpoint)
                np.testing.assert_allclose(batch["gradient_distractors"][i, slot].ravel(),
                                           direction / np.linalg.norm(direction), atol=1e-7)
        rich.distractor_ids[0, 0] = "unknown_1"
        with self.assertRaisesRegex(ValueError, "catalog"):
            rich.require_index(index, cache)

    def test_explicit_test_and_masks_preserve_indices(self):
        metadata = self.build("--splits", "test", "--method", "uniform", "--min-distance-mm", "200",
                              "--include-distractors")
        self.assertEqual(metadata["splits"], ["test"])
        with np.load(self.output, allow_pickle=False) as data:
            valid = data["valid"]
            self.assertTrue(valid.any() and not valid.all())
            self.assertEqual(set(data["skip_reasons"][~valid]), {"short_distance"})
            self.assertEqual(set(data["splits"]), {"test"})
            directions = data["directions"]
            mask = data["distractor_valid"]
            self.assertFalse(mask[~valid].any())
            np.testing.assert_array_equal(mask[valid].sum(axis=1), 1)
            np.testing.assert_array_equal(data["distractor_directions"][~mask], 0.)
            np.testing.assert_array_equal(directions[~valid], 0.)
            np.testing.assert_array_equal(directions[valid, 0], directions[valid, -1])
            np.testing.assert_allclose(np.linalg.norm(directions[valid], axis=(1, 2)), 1., atol=1e-6)

    def test_distractor_report_uses_unique_eligible_matches_and_hardest_valid_cosine(self):
        self.build("--include-distractors", "--splits", "validation")
        index = PairIndex(self.fixture.pref, "validation")
        cache = SimpleNamespace(fingerprint=preference_fingerprint(self.fixture.pref), horizon=5,
                                fetch=lambda ids: {})
        labels_file = GradientLabels(self.output, cache, include_distractors=True)
        labels_file.distractor_valid[0] = False
        labels_file.distractors[0] = 0.

        def predict(params, batch):
            direction = batch["gradient_target"]
            return np.ones(len(direction)), np.ones(len(direction)), direction

        report = evaluate_alignment(None, index, cache, labels_file, len(index.matches) + 1, predict)
        result = report["distractors"]
        self.assertEqual(result["count"], len(index.matches) - 1)
        expected = [1. - max(np.vdot(target, rival) for rival in rivals[mask])
                    for target, rivals, mask in zip(labels_file.target, labels_file.distractors,
                                                    labels_file.distractor_valid) if mask.any()]
        self.assertAlmostEqual(result["mean_gap"], np.mean(expected), places=6)
        self.assertEqual(result["own_win_fraction"], 1.)
        self.assertIn("own_win=100.0%", format_alignment(report))
        labels_file.distractor_valid[:] = False
        labels_file.distractors[:] = 0.
        report = evaluate_alignment(None, index, cache, labels_file, 3, predict)
        self.assertEqual(report["distractors"], dict(count=0, mean_gap=None, own_win_fraction=None))
        self.assertIn("own_win=n/a", format_alignment(report))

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


class DistractorTest(unittest.TestCase):
    def test_reject_misidentified_unmasked_or_nonunit_distractors(self):
        target = np.zeros((1, 5, 2), np.float32)
        target[0, 0, 0] = 1.
        directions = np.zeros((1, 5, 5, 2), np.float32)
        directions[0, 0] = target[0]
        mask = np.array([[True, False, False, False, False]])
        ids = np.array([["ketchup_1", "salad_dressing_1", "", "", ""]])
        args = dict(target=target, valid=np.array([True]), targets=np.array(["milk_1"]))
        validate_distractors(directions, mask, ids, **args)
        for name in ("milk_1", "basket_1", "plate_1", "salad_dressing_1", ""):
            corrupted = ids.copy()
            corrupted[0, 0] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_distractors(directions, mask, corrupted, **args)
        with self.assertRaises(ValueError):
            validate_distractors(directions * 2., mask, ids, **args)
        with self.assertRaises(ValueError):
            validate_distractors(directions, np.zeros_like(mask), ids, **args)

    def test_six_candidates_zero_projection_and_no_silent_truncation(self):
        matrix = np.zeros((3, 15))
        matrix[:2, :2] = np.eye(2)
        names = ["object_{}".format(i) for i in range(6)]
        goals = {name: np.ones(3) for name in names}
        goals[names[-1]] = np.array([0., 0., 1.])
        directions, valid, ids = labels.distractor_labels(matrix, names, names[0], goals, np.zeros(3), 0.)
        self.assertEqual(directions.shape, (5, 5, 3))
        self.assertEqual(ids, tuple(names[1:]))
        np.testing.assert_array_equal(valid, [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(directions[4], 0.)
        goals["extra_1"] = np.ones(3)
        with self.assertRaisesRegex(ValueError, "More than"):
            labels.distractor_labels(matrix, list(goals), names[0], goals, np.zeros(3), 0.)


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
