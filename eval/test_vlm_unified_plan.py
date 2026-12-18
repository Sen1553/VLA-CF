"""The VLM can compare a real pick with any unambiguous scene instruction."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.build_vlm_preferences import main, decide
from eval.pick_hybrid import route_comparison
from eval.pick_vlm_frames import window_exclusion
from eval.pick_vlm_plan import _targets
from eval.test_build_pick_preferences import write_source


class UnifiedPlanTest(unittest.TestCase):
    def test_hybrid_phase_is_relative_to_initial_distance_not_time(self):
        cfg = {"near_ratio": 0.6, "margin_m": 0.002}
        job = {"a": "bowl", "b": "box", "picked": "box",
               "start_context": {"relative_mm": {"box": [60, 0, 0], "bowl": [90, 0, 0]},
                                 "gain_mm": {"box": 10, "bowl": 10},
                                 "delta_mm": [10, 0, 0], "initial_distance_mm": 100}}
        evidence = route_comparison(job, cfg)
        self.assertEqual(evidence["phase"], "near")
        self.assertEqual(evidence["route"], "skip")
        self.assertEqual(evidence["gain_lead_mm"], 0)
        self.assertEqual(evidence["cosine_lead_mm"], 0)
        d = decide(dict(job, geometry=evidence, id="j", window_id="w", split="train", task="task",
                        stage="approach_1", v2_status="auto_labeled"), {})
        self.assertEqual(d["result"], "geometry_abstained")
        job["start_context"]["initial_distance_mm"] = 99
        self.assertEqual(route_comparison(job, cfg)["route"], "vlm")
        job["start_context"]["relative_mm"]["bowl"] = [0, 100, 0]
        for initial in (99, 100):
            job["start_context"]["initial_distance_mm"] = initial
            evidence = route_comparison(job, cfg)
            self.assertEqual(evidence["route"], "rule")
            self.assertEqual(evidence["cosine_lead_mm"], 10)
            self.assertGreater(evidence["gain_lead_mm"], 10)
            self.assertEqual(evidence, route_comparison(dict(job, a="box", b="bowl"), cfg))
        # A contradictory near motion must not be flipped into a training label.
        job["start_context"]["delta_mm"] = [0, 10, 0]
        self.assertEqual(route_comparison(job, cfg)["route"], "skip")
        job["start_context"]["initial_distance_mm"] = 0
        self.assertEqual(route_comparison(job, cfg)["reason"], "zero_initial_distance")

    def test_pairwise_evidence_requires_both_leads_and_uses_v2_margin(self):
        cfg = {"near_ratio": 0.6, "margin_m": 0.002}
        ctx = {"relative_mm": {"a": [100, 0, 0], "b": [1, 0, 0]}, "delta_mm": [10, 0, 0],
               "initial_distance_mm": 100}
        job = dict(a="a", b="b", picked="a", start_context=ctx)
        # Both lie along the displacement, but we overshoot b. Gain alone cannot decide.
        evidence = route_comparison(job, cfg)
        self.assertEqual(evidence["route"], "vlm")
        self.assertEqual(evidence["cosine_lead_mm"], 0)
        self.assertGreater(evidence["gain_lead_mm"], 2)
        ctx["relative_mm"]["b"] = [0, 100, 0]
        self.assertEqual(route_comparison(job, cfg)["route"], "rule")
        self.assertEqual(route_comparison(job, dict(cfg, margin_m=0.011))["route"], "skip")

    def test_unseen_scene_can_use_never_picked_instructions(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            raw, prefs = root / "picks.hdf5", root / "v2"
            write_source(raw)
            build_pick_preferences(Args(raw, output_dir=prefs, train_fraction=0., validation_fraction=0.))
            plan = main(["plan", "--preferences-dir", str(prefs), "--work-dir", str(root / "work"),
                         "--splits", "test", "--limit-per-task", "1", "--start-control"])
        self.assertEqual(plan["modes"], ["motion", "start"])
        self.assertEqual(len(plan["episode_tasks"]), 20)
        self.assertEqual(set(plan["episode_tasks"].values()), {"fixture"})
        self.assertEqual(plan["catalog_targets"]["object_scene"], ["ketchup_1", "milk_1", "salad_dressing_1"])
        jobs = plan["jobs"]
        self.assertEqual(len(jobs), 2)
        self.assertEqual(len({job["window_id"] for job in jobs}), 1)
        picked = jobs[0]["picked"]
        self.assertIn(picked, ("milk_1", "ketchup_1"))
        for job in jobs:
            self.assertIn(picked, (job["a"], job["b"]))
            self.assertEqual(job["split"], "test")
        self.assertEqual(sum("salad_dressing_1" in (job["a"], job["b"]) for job in jobs), 1)

    def test_unique_descriptions_are_local_to_each_layout(self):
        bowls = {"bowl_1": "pick up the bowl next to the plate",
                 "bowl_2": "pick up the bowl on the box", "plate_1": "pick up the plate"}
        ambiguous = dict(bowls, bowl_2="Pick up the bowl NEXT to the plate.")
        replaced = {"cup_1": "pick up the cup", "bowl_1": bowls["bowl_1"]}
        scene = {"catalogs": {"layout_1": bowls, "layout_3": replaced},
                 "candidate_objects": {"layout_1": ["bowl_1", "bowl_2"],
                                       "layout_3": ["cup_1", "bowl_1", "unresolved_1"]}}
        self.assertEqual(_targets(scene), {"layout_1": ["bowl_1", "bowl_2"],
                                           "layout_3": ["bowl_1", "cup_1"]})
        with self.assertRaises(ValueError):
            _targets({"catalogs": {"layout_2": ambiguous}})

    def test_geometric_abstentions_and_physical_exclusions(self):
        row = dict(window_start=0, first_pick_observation_index=13, attempt_start=0, label_status="abstained")
        for reason in ("ambiguous_motion", "local_target_not_confirmed", "insufficient_target_progress",
                       "undefined_object_direction"):
            self.assertIsNone(window_exclusion(dict(row, abstain_reason=reason), 10))
        for reason in ("grasp_or_pick_window", "shared_motion", "insufficient_motion",
                       "unconfirmed_retry", "multiple_grasp_targets"):
            self.assertEqual(window_exclusion(dict(row, abstain_reason=reason), 10), reason)
        for close in (5, None):
            self.assertEqual(window_exclusion(dict(row, label_status="auto_labeled"), close),
                             "not_before_first_close")


if __name__ == "__main__":
    unittest.main()
