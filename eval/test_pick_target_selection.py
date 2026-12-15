"""Query-level divergence, calibration, split isolation, and pair provenance."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_preference_dataset import PreferenceDataset
from eval.pick_preference_pairs import build_pairs
from eval.pick_target_selection import SelectionConfig, select_target_windows
from eval.test_build_pick_preferences import read_rows, write_source


def example(key, target, dx, *, split="train", group="g", t=5):
    positions = {"a": np.array([0.2, 0., 0.]), "b": np.array([-0.2, 0., 0.]),
                 "c": np.array([0., 0.5, 0.])}
    delta = np.array([dx, 0.02, -0.005])
    early = {"window_id": key, "split": split, "split_group_id": split + group, "scene_id": "s",
             "trajectory_picked_object_id": target, "source_id": "file", "trajectory_id": key,
             "label_status": "abstained", "phase": "unknown", "abstain_reason": "outside_last_supported_attempt",
             "window_start": t, "window_target_object": None, "label_weight": 0.0}
    late = dict(early, window_id=key + "_late", window_start=t + 10, label_status="auto_labeled",
                phase="grasp", window_target_object=target, label_weight=0.5, abstain_reason="")
    motion = {"early": True, "objects": positions, "start": np.array([0., -0.2, 0.2]),
              "quat": np.array([0., 0., 0., 1.]), "grip": np.zeros(2), "progress": 0.02,
              "attempt": 0, "continuation": 0.01, "command": delta[:2] * 10, "delta": delta, "future": 2 * delta}
    return [early, late], {key: motion}


def select(examples, **changes):
    rows = [row for group, _ in examples for row in group]
    motions = {k: v for _, m in examples for k, v in m.items()}
    report = select_target_windows(rows, motions, SelectionConfig(**changes), min_progress=0.005,
                                   min_train_trajectories=1, window_limit=4, max_cross_negatives=2)
    return [r for r in rows if r["phase"] == "target_selection"], report


class SelectionTest(unittest.TestCase):
    def test_faster_motion_in_the_same_direction_is_not_a_fork(self):
        a, b = example("x", "a", 0.04), example("y", "b", 0.02)
        for m, speed in ((a[1]["x"], 2), (b[1]["y"], 1)):
            m["delta"] = np.array([speed * 0.02, speed * 0.04, -0.04 if speed == 1 else -0.001])
            m["future"] = 2 * m["delta"]
        self.assertFalse(select([a, b])[0])

    def test_filter_rejects_shared_motion_and_inconsistent_future_or_commands(self):
        for field, value in (("delta", np.array([0.02, 0.02, -0.005])),
                             ("command", np.array([0.3, 0.])), ("future", np.array([0.1, 0., 0.])),
                             ("continuation", -0.01), ("progress", 0.),
                             ("early", False), ("start", np.array([0.05, -0.2, 0.2])),
                             ("grip", np.ones(2)), ("quat", np.array([1., 0., 0., 0.]))):
            with self.subTest(field=field):
                a, b = example("x", "a", 0.02), example("y", "b", -0.02)
                b[1]["y"][field] = value
                chosen, _ = select([a, b])
                self.assertEqual(chosen, [])
                self.assertIsNone(a[0][0]["window_target_object"])
                self.assertEqual(a[0][0]["phase"], "common_prefix")

    def test_no_mixing_resets_across_splits_or_query_times(self):
        chosen, _ = select([example("x", "a", 0.02), example("y", "b", -0.02, t=10),
                            example("v", "b", -0.02, split="validation")])
        self.assertFalse(chosen)

    def test_same_target_noise_uses_only_train_repeats(self):
        base = [example("x", "a", 0.02), example("y", "b", -0.02),
                example("x2", "a", 0.005), example("x3", "a", 0.007, group="another")]
        expected, report = select(copy.deepcopy(base), min_noise_pairs=1)
        self.assertTrue(expected)
        self.assertAlmostEqual(report["thresholds"][0]["threshold"], 0.015)
        extra = [example("v1", "a", 0.2, split="validation"), example("v2", "a", -0.2, split="validation")]
        actual, changed = select(base + extra, min_noise_pairs=1)
        self.assertEqual(report["thresholds"], changed["thresholds"])
        self.assertEqual(expected, actual)

    def test_only_verified_competitor_is_emitted_even_with_third_active_class(self):
        cases = [example("x", "a", 0.02), example("y", "b", -0.02), example("z", "c", 0., t=10)]
        chosen, _ = select(cases)
        self.assertEqual(len(chosen), 2)
        rows = chosen + [case[0][1] for case in cases]
        matches, pairs, _ = build_pairs(rows, {"s": {k: "pick " + k for k in "abc"}}, 1)
        early = [m for m in matches if m["window_id"] in ("x", "y")]
        self.assertEqual(len(early), 4)
        self.assertNotIn("c", {m["scoring_object_id"] for m in early})
        self.assertEqual({(r["positive_window_id"], r["negative_window_id"]) for r in pairs
                          if r["positive_window_id"] in ("x", "y")}, {("x", "y"), ("y", "x"), ("x", "x"), ("y", "y")})
        chosen[0]["selection_links"][0]["window_id"] = "z_late"
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            build_pairs(rows, {"s": {k: "pick " + k for k in "abc"}}, 1)

    def test_real_index_recovers_a_fork_beyond_the_approach_radius(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, directory = Path(tmp) / "source.hdf5", Path(tmp) / "index"
            write_source(path)
            with h5py.File(path, "r+") as f:
                for group in f["data"].values():
                    sign = 1 if group.attrs["actual_picked_object_id"] == "ketchup_1" else -1
                    eef = group["obs/ee_pos"][:]
                    eef[:6] = np.linspace([0.2, -0.25, 0.], [0.2 + sign * 0.04, -0.15, 0.], 6)
                    if sign > 0:
                        eef[10:13, 0] = [0.36, 0.38, 0.4]
                    eef[5:11] = np.linspace(eef[5], eef[10], 6)
                    group["obs/ee_pos"][:] = eef
                    group["state"][:, :3] = eef
                    group["actions"][:5, 0] = sign * 0.25
                    group["policy_queries/query_000000/actions"][:5, 0] = sign * 0.25
            args = Args(path, output_dir=directory, max_cross_negatives=1, label_mode="legacy")
            with contextlib.redirect_stdout(io.StringIO()):
                report = build_pick_preferences(args)
            self.assertEqual(report["target_selection"]["recovered_windows"], 20)
            self.assertEqual(report["target_selection"]["same_initial_links_by_split"],
                             {"train": 7, "validation": 1, "test": 2})
            dataset = PreferenceDataset(directory)
            self.assertEqual(dataset.manifest["phase_sampling_weights"]["target_selection"], 0.45)
            early = [r for r in read_rows(directory, "windows") if r["window_start"] == 0]
            self.assertTrue(all(r["phase"] == "target_selection" and r["selected_for_training"] for r in early))
            pairs = [p for p in read_rows(directory, "pairs") if p["positive_window_id"].endswith(":q0")
                     and p["pair_type"] == "cross_trajectory"]
            self.assertEqual(len(pairs), 20)
            pair = dataset.load_pair(pairs[0]["pair_id"])
            self.assertNotEqual(pair["positive"]["inputs"]["image"][0, 0, 0],
                                pair["negative"]["inputs"]["image"][0, 0, 0])
            self.assertEqual(pair["positive"]["inputs"]["actions"][0, 0],
                             -pair["negative"]["inputs"]["actions"][0, 0])
            args.selection.enabled = False
            args.output_dir = Path(tmp) / "before"
            with contextlib.redirect_stdout(io.StringIO()):
                old = build_pick_preferences(args)
            self.assertNotIn("target_selection", old["selected_phases"])
            self.assertNotIn("phase_sampling_weights", json.loads((args.output_dir / "manifest.json").read_text()))


if __name__ == "__main__":
    unittest.main()
