"""Trace an ambiguous reach through offline labeling and frozen-cache training inputs."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_instruction_catalog import catalog_for_episode
from eval.pick_window_labels import DirectionalConfig, annotate_episode, discard_shared_motion
from eval.test_build_pick_preferences import read_rows, write_source
from pick_scorer import export_features
from pick_scorer.cache import FeatureCache, pair_batch
from pick_scorer.data import PairIndex


def _add_turn(group):
    """Extend demo_0 by two queries, shifting the recorded pick from step 13 to 23."""
    group.attrs.update(num_samples=25, num_observations=26, first_pick_observation_index=23,
                       pick_end_observation_index=23, episode_end_observation_index=25)
    for key in ("actions", "image", "wrist_image", "state", "obs/ee_pos", "obs/eef_quat",
                "label_evidence/object_positions", "label_evidence/grasp_contact", "label_evidence/lift_height"):
        values = group[key][:]
        del group[key]
        group[key] = np.concatenate([np.repeat(values[:1], 10, axis=0), values])
    # At t=5 the new motion equally approaches milk and ketchup. Only the turn
    # relative to t=0 and the continued approach after t=10 favor milk.
    points = [[.15, -.4, 0], [.2, -.3, 0], [.2, -.2, 0], [.12, -.12, 0], [.04, -.04, 0]]
    path = np.concatenate([np.linspace(a, b, 5, endpoint=False) for a, b in zip(points, points[1:])])
    group["obs/ee_pos"][:21] = np.vstack([path, points[-1]])
    group["state"][:, :3] = group["obs/ee_pos"][:]
    for key, offset in (("image", 0), ("wrist_image", 40)):
        group[key][:] = np.broadcast_to((np.arange(26) + offset)[:, None, None, None], group[key].shape)
    group["actions"][:20, :3] = np.diff(group["obs/ee_pos"][:21], axis=0)
    del group["policy_query_id"], group["policy_query_step"]
    group["policy_query_id"] = np.repeat(np.arange(5), 5)
    group["policy_query_step"] = np.tile(np.arange(5), 5)
    for q in range(5):
        start = q * 5
        query = group.require_group("policy_queries/query_{:06d}".format(q))
        query.attrs.update(observation_index=start, executed_steps=5, planned_execution_steps=5)
        if "actions" in query:
            del query["actions"]
        query["actions"] = group["actions"][start:start + 5]


class ApproachPipelineTest(unittest.TestCase):
    def _episode(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source = Path(tmp.name) / "picks.hdf5"
        write_source(source)
        handle = h5py.File(source, "r+")
        self.addCleanup(handle.close)
        g = handle["data/demo_0"]
        _add_turn(g)
        return g

    def _at(self, g, start=5, version="v2"):
        row, = annotate_episode(g, [{"window_start": start, "window_length": 5}],
                                catalog_for_episode(g), DirectionalConfig(version=version))
        return row

    def test_future_cannot_relabel_straight_shared_reach_or_wrong_direction(self):
        g = self._episode()
        self.assertEqual(self._at(g, version="v1")["label_status"], "abstained")
        self.assertEqual(self._at(g)["label_confidence"], "approach_trend")
        # A straight reach towards two equidistant objects.
        g["obs/ee_pos"][0] = [.2, -.35, 0.]
        row = self._at(g)
        self.assertEqual(row["label_status"], "abstained")
        self.assertEqual(row["evidence"]["approach"]["reason"], "no_direction_change")
        # Both objects become nearer, but the current action distinctly favors ketchup.
        g["obs/ee_pos"][10] = [.25, -.2, 0.]
        row = self._at(g)
        self.assertEqual(row["label_weight"], 0.)
        self.assertEqual(row["evidence"]["approach"]["reason"], "different_target")

    def test_lookahead_cannot_cross_a_close_contact_or_pick_or_use_a_reversal(self):
        g = self._episode()
        for key, idx, value, why in (
                ("label_evidence/grasp_contact", (18, 0), True, "insufficient_future"),
                ("actions", (17, 6), 1., "insufficient_future"),
                ("obs/ee_pos", (13, 0), .3, "interrupted_progress"),
                ("label_evidence/object_positions", (16, 1, 0), .45, "moving_object")):
            with self.subTest(key=key):
                original = g[key][idx]
                g[key][idx] = value
                row = self._at(g)
                self.assertEqual(row["label_status"], "abstained")
                self.assertEqual(row["evidence"]["approach"]["reason"], why)
                g[key][idx] = original
        g.attrs["first_pick_observation_index"] = 20
        g["label_evidence/lift_height"][20, 0] = .05
        self.assertEqual(self._at(g)["evidence"]["approach"]["reason"], "insufficient_future")

    def test_reopen_only_recovers_a_close_near_the_same_target(self):
        g = self._episode()
        g["actions"][18, 6] = 1.
        self.assertEqual(self._at(g, 10, "v1")["abstain_reason"], "before_last_attempt")
        row = self._at(g, 10)
        self.assertEqual(row["label_weight"], 1.)
        self.assertEqual(row["retry_close"], 19)
        self.assertEqual(row["retry_target"], "milk_1")
        self.assertTrue(row["earlier_attempt"])
        self.assertEqual(self._at(g, 15)["abstain_reason"], "gripper_closed")
        for point in ([.38, 0., 0.], [.2, 0., 0.], [-1., 0., 0.]):
            g["obs/ee_pos"][19] = point
            self.assertEqual(self._at(g, 10)["abstain_reason"], "unconfirmed_retry")
        g["label_evidence/grasp_contact"][19, 1] = True
        self.assertEqual(self._at(g, 10)["abstain_reason"], "multiple_grasp_targets")

    def test_shared_motion_veto_is_scoped_to_one_reset_layout_split_and_time(self):
        g = self._episode()
        base = dict(self._at(g, 10), scene_variant_id="layout", split_group_id="reset",
                    split="train", trajectory_picked_object_id="milk_1")
        motions = {"a": (np.zeros(3), np.array([.04, 0., 0.])),
                   "b": (np.zeros(3), np.array([.03, 0., 0.]))}
        for diff in ({"split": "validation"}, {"split_group_id": "other"},
                     {"scene_variant_id": "other"}, {"window_start": 0},
                     {"trajectory_picked_object_id": "milk_1"}, {}):
            left = dict(base, window_id="a")
            right = dict(base, window_id="b", trajectory_picked_object_id="ketchup_1")
            right.update(diff)
            discard_shared_motion([left, right], motions, .002)
            if diff:
                self.assertEqual(left["label_status"], "auto_labeled")
            else:
                self.assertEqual(left["abstain_reason"], "shared_motion")
                self.assertIsNone(left["window_target_object"])
                self.assertEqual(right["label_weight"], 0.)

    def test_weak_weight_reaches_both_pair_types_without_future_frames_or_actions(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source, prefs, features = [Path(tmp.name) / name for name in ("picks.hdf5", "prefs", "features.hdf5")]
        write_source(source)
        with h5py.File(source, "r+") as handle:
            g = handle["data/demo_0"]
            _add_turn(g)
            expected = g["actions"][5:10].astype(np.float32)

        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(source, output_dir=prefs, train_fraction=1., validation_fraction=0.))
        row, = [w for w in read_rows(prefs, "windows") if w["trajectory_id"] == "demo_0" and w["window_start"] == 5]
        self.assertEqual(row["label_confidence"], "approach_trend")
        self.assertEqual(row["label_weight"], .5)
        self.assertEqual(row["window_target_object"], "milk_1")
        self.assertEqual(row["evidence"]["approach"]["future_steps"], 10)

        def encode(inputs):
            self.assertEqual(set(inputs), {"image", "wrist_image", "state", "prompt"})
            return np.array([[inputs[key][0, 0, 0] for key in ("image", "wrist_image")]]), np.ones(1, dtype=bool)

        with mock.patch.object(export_features, "Pi05Encoder") as encoder, contextlib.redirect_stdout(io.StringIO()):
            encoder.return_value.metadata = {}
            encoder.return_value.encode.side_effect = encode
            export_features.export_features(export_features.Args(prefs, "unused", features, splits=("train",)))
        index = PairIndex(prefs, "train")
        positions = [i for i, p in enumerate(index.pair_rows) if p["positive_window_id"] == row["window_id"]]
        batch, pairs = pair_batch(index, FeatureCache(features, prefs), positions)
        self.assertEqual({p["pair_type"] for p in pairs}, {"instruction_swap", "cross_trajectory"})
        np.testing.assert_array_equal(batch["pair_weight"], np.full(len(pairs), .5))
        # pair_batch stores positive examples before negatives.
        np.testing.assert_array_equal(batch["context"][:len(pairs), 0], np.tile([5, 45], (len(pairs), 1)))
        np.testing.assert_array_equal(batch["actions"][:len(pairs)], np.stack([expected] * len(pairs)))
