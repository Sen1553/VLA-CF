"""Geometry-only routing and pair diagnostics without a simulator or VLM."""

import math
import unittest

from eval.pick_hybrid import route_comparison
from eval.pick_pair_sampling import attach_sampling


CFG = {"margin_m": .002, "near_ratio": .6, "initial_ratio": .95}


def job(wid, picked, positions, delta):
    gains = {k: math.hypot(*v) - math.dist(v, delta) for k, v in positions.items()}
    ctx = {"relative_mm": positions, "delta_mm": delta, "gain_mm": gains, "initial_distance_mm": 200}
    j = {"a": "x", "b": "y", "picked": picked, "window_id": wid, "start_context": ctx}
    j["geometry"] = route_comparison(j, CFG)
    return j


def annotate(jobs, positive, negative):
    matches = [{"match_id": k, "window_id": w, "scoring_object_id": t}
               for k, (w, t) in enumerate((positive, negative))]
    kind = "instruction_swap" if positive[0] == negative[0] else "cross_trajectory"
    pair = {"split": "train", "pair_type": kind, "positive_match_id": 0, "negative_match_id": 1}
    attach_sampling([pair], matches, {"jobs": jobs, "hybrid": CFG})
    return pair["sampling"]


class SamplingTests(unittest.TestCase):
    def test_phase_boundaries_and_opposing_evidence(self):
        def route(distance, delta):
            return job("a", "x", {"x": [distance, 0, 0], "y": [0, distance, 0]}, delta)["geometry"]

        for distance, reason in ((190, "initial_unresolved"), (120, "near_unresolved")):
            self.assertEqual(route(distance, [10, 10, 0])["skip_reason"], reason)
            self.assertEqual(route(distance, [10, 0, 0])["route"], "rule")
        for distance in (121, 189):
            self.assertEqual(route(distance, [10, 10, 0])["route"], "vlm")
            self.assertEqual(route(distance, [0, 10, 0])["skip_reason"], "clear_rival_motion")
            self.assertEqual(route(distance, [1, 0, 0])["skip_reason"], "insufficient_motion")

    def test_swap_static_proxy_and_motion(self):
        def swap(distance, delta):
            j = job("a", "x", {"x": [150, 0, 0], "y": [0, distance, 0]}, delta)
            return annotate([j], ("a", "x"), ("a", "y"))

        self.assertEqual(swap(170, [10, 0, 0])["tier"], "close")
        self.assertEqual(swap(171, [10, 0, 0])["tier"], "standard")
        self.assertEqual(swap(140, [10, 0, 0])["tier"], "reversal")
        # Accepted VLM votes can support small positive leads, never ties
        # or negative projected leads even if the start proxy is wrong.
        self.assertEqual(swap(140, [11, 10, 0])["tier"], "reversal")
        self.assertEqual(swap(140, [10, 10, 0])["tier"], "weak")
        self.assertFalse(swap(140, [10, 11, 0])["static_wrong_supported"])

    def test_shared_launch_keeps_swap_without_boost(self):
        pos = {"x": [200, 0, 0], "y": [0, 190, 0], "z": [200, 1, 0]}
        j = job("a", "x", pos, [10, 0, 0])
        k = dict(j, b="z")
        k["geometry"] = route_comparison(k, CFG)
        self.assertEqual(annotate([j], ("a", "x"), ("a", "y"))["tier"], "reversal")
        self.assertEqual(annotate([j, k], ("a", "x"), ("a", "y"))["tier"], "weak")

    def test_cross_compares_same_prompt_in_both_contexts(self):
        a = job("a", "x", {"x": [180, 0, 0], "y": [0, 180, 0]}, [10, 0, 0])
        b = job("b", "y", {"x": [150, 0, 0], "y": [0, 165, 0]}, [0, 10, 0])
        x = annotate([a, b], ("a", "x"), ("b", "x"))
        y = annotate([a, b], ("b", "y"), ("a", "y"))
        self.assertEqual((x["start_gap_mm"], x["tier"]), (-30., "reversal"))
        self.assertEqual((y["start_gap_mm"], y["tier"]), (15., "close"))
        with self.assertRaisesRegex(ValueError, "share an instruction"):
            annotate([a, b], ("a", "x"), ("b", "y"))
        b["geometry"]["gain_lead_mm"] = -1.
        self.assertEqual(annotate([a, b], ("a", "x"), ("b", "x"))["tier"], "weak")
