"""CF19 scene semantics and paired train-only planning without MuJoCo."""

from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval import layout_plan as plan
from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_instruction_catalog import _layout, candidate_ids
from eval.test_build_pick_preferences import write_source
from eval.test_pick_instruction_catalog import _episodes
from pick_scorer.common import file_sha256
from pick_scorer.data import PairIndex


class Recorded(dict):
    def __init__(self, group):
        super().__init__(object_names=np.array(_names(group)))
        self.attrs = group.attrs


def _names(group):
    return list(candidate_ids(group)) + ["basket_1" if "_object/" in group.attrs["task_key"] else "plate_1"]


def _episode(suite, number):
    return list(_episodes(suite))[number - 1]


class LayoutSemanticsTest(unittest.TestCase):
    def test_all_pick_pool_tasks_have_semantic_candidates(self):
        pool = plan._pick_pool()
        counts = Counter()
        for suite in ("object", "ood", "spatial"):
            for group in _episodes(suite):
                key = group.attrs["task_key"]
                if key not in pool:
                    continue
                counts[suite] += 1
                self.assertEqual(pool[key], group.attrs["scene_id"])
                proposals = list(plan._swaps(group, _names(group)))
                self.assertTrue(proposals, key)
                for option in proposals:
                    stacks = option["groups"]
                    self.assertNotEqual(plan._kind(stacks[0][0]), plan._kind(stacks[1][0]))
                    self.assertEqual(option["targets"], [s[-1] for s in stacks])
                    self.assertEqual(len(set(option["prompts"])), 2)
                    self.assertTrue(all({"basket_1", "plate_1"}.isdisjoint(s) for s in stacks))
        self.assertEqual(counts, dict(object=5, ood=7, spatial=7))

    def test_ood_anchor_rebound_and_stale_override_ignored(self):
        group = _episode("ood", 2)
        places = {k: p for _, k, p in _layout(group)[1] if k in _names(group)}
        before = plan._prompts(group, places)
        places["coke_1"], places["cookies_1"] = places["cookies_1"], places["coke_1"]
        group.attrs.update(collection_prompt=before["akita_black_bowl_1"],
                           requested_object_id="akita_black_bowl_1")
        after = plan._prompts(group, places)
        self.assertIn("between the plate and the coke can", before["akita_black_bowl_1"])
        self.assertIn("between the plate and the cookie box", after["akita_black_bowl_1"])
        self.assertIn("next to the cookie box", after["akita_black_bowl_2"])
        choices = list(plan._swaps(group, _names(group)))
        self.assertEqual([a["targets"] for a in choices], [["coke_1", "cookies_1"]])

    def test_stack_translation_and_actual_support_rechecked(self):
        group = _episode("spatial", 7)
        names = _names(group)
        option, = plan._swaps(group, names)
        left, right = option["groups"]
        self.assertEqual(left, ["cookies_1", "akita_black_bowl_2"])
        self.assertEqual(right, ["glazed_rim_porcelain_ramekin_1", "akita_black_bowl_1"])
        self.assertIn("on the cookie box", option["prompts"][0])
        self.assertIn("on the ramekin", option["prompts"][1])
        old = {left[0]: [.1, 0., .04], left[1]: [.105, 0., .12],
               right[0]: [-.1, .1, .05], right[1]: [-.11, .1, .13], "plate_1": [.2, .2, .05]}
        new = {k: np.array(v) for k, v in old.items()}
        for k in left:
            new[k][:2] += [-.2, .1]
        for k in right:
            new[k][:2] += [.2, -.1]
        recording = Recorded(group)
        plan.validate_layout(recording, option, old, new)
        with self.assertRaisesRegex(ValueError, "prompts"):
            plan.validate_layout(recording, dict(option, prompts=option["prompts"][::-1]), old, new)
        for invalid in (old, dict(new, akita_black_bowl_2=old[left[1]]),
                        dict(new, akita_black_bowl_2=[-.095, .1, .03])):
            with self.assertRaisesRegex(ValueError, "positions"):
                plan.validate_layout(recording, option, old, invalid)

    def test_cross_height_swap_fills_missing_half_plane(self):
        group = _episode("ood", 13)
        other = "glazed_rim_porcelain_ramekin_1"
        swap, = [s for s in plan._swaps(group, _names(group)) if s["targets"] == ["banana_1", other]]
        self.assertEqual(swap["groups"], [["banana_1"], [other]])
        positions = {"banana_1": np.array([0., -.2, .3]), other: np.array([0., .1, .04])}
        option, = plan._options([swap], positions, np.zeros(3), 60.)
        self.assertEqual(option["original_bins"], [6, 2])
        self.assertEqual(option["swapped_bins"], [2, 6])
        self.assertEqual(list(plan._options([swap], positions, np.array([0., -.3, 0.]), 1.)), [])
        self.assertEqual(list(plan._options([swap], positions, positions[other], 1.)), [])

    def test_rare_bearings_prioritized_across_windows_and_alternatives(self):
        common = dict(targets=["a", "b"], swapped_bins=[0, 4], min_angle_deg=180.)
        rare = dict(targets=["a", "b"], swapped_bins=[2, 5], min_angle_deg=135.)
        hist = {"a": [200, 0, 0, 0, 0, 0, 0, 0], "b": [0, 0, 0, 0, 100, 0, 0, 0]}
        candidates = [dict(task_key="t", window_id=wid, split_group_id="init", alternatives=options)
                      for wid, options in (("first", [common]), ("second", [common, rare]))]
        selected, added = plan._sample(candidates, hist, True, 7, 1, 1, 2)
        self.assertEqual(selected[0]["window_id"], "second")
        self.assertEqual(selected[0]["alternatives"], [rare, common])
        self.assertEqual(added["a"][2], 1)
        self.assertEqual(added["a"][0], 0)


class LayoutPlanTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        self.source, self.prefs = folder / "small.hdf5", folder / "prefs"
        write_source(self.source)
        with h5py.File(self.source, "r+") as handle:
            for group in handle["data"].values():
                facts = ["(on {} floor_slot_{})".format(obj.decode(), i)
                         for i, obj in enumerate(group["object_names"][:])]
                group.attrs["bddl_file_content"] = "(:init " + " ".join(facts) + ")"
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.source, output_dir=self.prefs))
        self.index = PairIndex(self.prefs, "train")

    def run_plan(self, *, pilot=True, seed=7, count=2):
        with patch.object(plan, "_pick_pool", return_value={"fixture": "object_scene"}), \
                contextlib.redirect_stdout(io.StringIO()):
            return plan.plan_windows(self.index, pilot=pilot, seed=seed, inits_per_task=5 if pilot else None,
                                     windows_per_trajectory=count, max_alternatives=2, min_angle_deg=20.)

    def test_reproducible_pilot_and_per_trajectory_full(self):
        rows, stats = self.run_plan()
        self.assertEqual(json.loads(json.dumps([rows, stats], allow_nan=False)), [rows, stats])
        self.assertEqual(stats["selected"], 10)
        self.assertEqual(len({r["split_group_id"] for r in rows}), 5)
        self.assertEqual(set(Counter(r["split_group_id"] for r in rows).values()), {2})
        self.assertTrue(all(r["split"] == "train" and 0 < len(r["alternatives"]) <= 2 for r in rows))
        validation = PairIndex(self.prefs, "validation")
        held_out = {r["split_group_id"] for r in validation.windows.values()}
        self.assertFalse(held_out.intersection(r["split_group_id"] for r in rows))
        self.assertEqual(sum(map(sum, stats["train_direction_histogram"].values())), len(self.index.matches))
        self.assertEqual(sum(map(sum, stats["proposed_direction_histogram"].values())), 20)
        self.index.windows = dict(reversed(list(self.index.windows.items())))
        self.assertEqual(self.run_plan(), (rows, stats))
        self.assertNotEqual(self.run_plan(seed=23)[0], rows)
        full, _ = self.run_plan(pilot=False, count=1)
        self.assertEqual(len(full), len({r["trajectory_id"] for r in self.index.windows.values()}))
        self.assertEqual(len(full), len({r["trajectory_id"] for r in full}))

    def test_reject_wrong_split_or_task_before_opening_sources(self):
        with patch.object(plan.calibration, "_verify_file") as verify:
            with self.assertRaisesRegex(ValueError, "pick_pool"):
                plan.plan_windows(self.index, pilot=True, seed=7, inits_per_task=5,
                                  windows_per_trajectory=2, max_alternatives=2, min_angle_deg=30)
            self.index = PairIndex(self.prefs, "validation")
            with self.assertRaisesRegex(ValueError, "train"):
                self.run_plan()
            verify.assert_not_called()

    def test_exclude_near_prior_contact_and_changed_recording(self):
        demo = next(w["trajectory_id"] for w in self.index.windows.values() if w["window_start"] == 5)
        near = next(w["window_id"] for w in self.index.windows.values() if w["trajectory_id"] != demo)
        for pair in self.index.pair_rows:
            if pair["pair_type"] == "instruction_swap" and pair["positive_window_id"] == near:
                pair["sampling"] = dict(near=True)
        with h5py.File(self.source, "r+") as h:
            h["data/" + demo + "/label_evidence/grasp_contact"][1, 0] = True
        with self.assertRaisesRegex(ValueError, "HDF5 differs"):
            self.run_plan()
        next(iter(self.index.source_manifest.values()))["sha256"] = file_sha256(self.source)
        rows, stats = self.run_plan(pilot=False)
        self.assertTrue(all(r["window_id"] != near and r["trajectory_id"] != demo for r in rows))
        rejected = stats["tasks"]["fixture"]["rejected"]
        for reason in ("phase", "prior_contact_or_motion", "close_or_contact"):
            self.assertGreater(rejected[reason], 0)


if __name__ == "__main__":
    unittest.main()
