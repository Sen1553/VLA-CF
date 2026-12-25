"""Stage-aware review decisions without an API or simulator."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from eval.build_vlm_preferences import decide
from eval.pick_hybrid import HYBRID_PLAN_VERSION, V2_HYBRID_VERSION, route_plan, routing_config
from eval.pick_vlm_markers import MarkerError
from eval.pick_vlm_plan import _pilot, _route_and_mark


CFG = routing_config(.002, HYBRID_PLAN_VERSION)
OLD = routing_config(.002, V2_HYBRID_VERSION)


def job(q, distance, offset, delta, episode="src:demo_1"):
    return dict(id=str(q), task="scene", split="train", stage="approach", v2_status="fixture",
                a="target", b="other", picked="target", window_id=episode + ":q" + str(q),
                frames={"0": ["main", "wrist"]},
                start_context={"relative_mm": {"target": [distance, 0, 0], "other": [0, offset, 0]},
                               "gain_mm": {"target": 10, "other": 0},
                               "delta_mm": delta, "initial_distance_mm": 200})


class StagedTests(unittest.TestCase):
    def test_early_check_has_veto_even_when_rule_agrees(self):
        j = job(2, 160, 149, [10, 0, 0])
        self.assertEqual(route_plan([j], OLD)[0]["route"], "rule")
        j["geometry"] = route_plan([j], CFG)[0]
        self.assertEqual(j["geometry"]["review_reason"], "early_static_reversal")
        for choice, result in (("tie", "tie"), ("unknown", "unknown"),
                               ("B", "pick_conflict"), ("A", "accepted")):
            self.assertEqual(decide(j, {"motion": {"choice": choice}})["result"], result)

    def test_stages_and_repeated_windows(self):
        jobs = [job(0, 190, 190, [10, 10, 0]), job(1, 180, 185, [10, 0, 0]),
                job(2, 165, 165, [10, 10, 0]), job(3, 150, 160, [10, 10, 0]),
                job(4, 120, 120, [10, 10, 0]), job(5, 110, 110, [10, 0, 0]),
                job(6, 100, 100, [1, 0, 0])]
        ds = route_plan(jobs, CFG)
        self.assertEqual([d["route"] for d in ds], ["skip", "rule", "vlm", "skip", "vlm", "rule", "skip"])
        self.assertEqual(ds[3]["phase"], "middle")
        self.assertEqual(ds[4]["phase"], "near")
        self.assertEqual(ds[3]["skip_reason"], "other_comparison_selected")
        self.assertEqual(ds, route_plan(jobs[::-1], CFG)[::-1])
        self.assertEqual(ds, route_plan([dict(j, a="other", b="target") for j in jobs], CFG))
        extra = job(4, 120, 120, [10, 10, 0], episode="other_src:demo_1")
        self.assertEqual(route_plan(jobs + [extra], CFG)[-1]["route"], "vlm")

    def test_two_early_comparisons_per_episode_keep_one_shared_later_slot(self):
        config = routing_config(.002, HYBRID_PLAN_VERSION, early_limit=2)
        # Two different rivals in the same window each consume a comparison.
        first = job(2, 175, 175, [10, 10, 0])
        first["start_context"]["relative_mm"]["third"] = [0, 176, 0]
        second = dict(first, id="2b", b="third")
        jobs = [job(1, 180, 181, [10, 0, 0]), first, second,
                job(3, 165, 170, [10, 10, 0]), job(4, 145, 150, [10, 10, 0]),
                job(5, 115, 115, [10, 10, 0]), job(6, 180, 181, [10, 0, 0], "src:demo_2")]
        decisions = route_plan(jobs, config)
        self.assertEqual([d["route"] for d in decisions],
                         ["rule", "vlm", "vlm", "skip", "skip", "vlm", "vlm"])
        self.assertEqual(decisions[3]["skip_reason"], "other_comparison_selected")
        self.assertEqual(decisions, route_plan(jobs[::-1], config)[::-1])
        self.assertEqual(route_plan(jobs, CFG)[2]["route"], "skip")

    def test_descent_when_horizontal_and_3d_disagree(self):
        j = job(3, 0, 0, [59.54, -1.30, -25.79])
        j["start_context"].update(relative_mm={"target": [125.7, -27.77, -252.45],
                                               "other": [194.54, -122.76, -263.42]},
                                  initial_distance_mm=390.)
        self.assertEqual(route_plan([j], OLD)[0]["route"], "skip")
        g = route_plan([j], CFG)[0]
        self.assertEqual((g["route"], g["review_reason"]), ("vlm", "xy_xyz_conflict"))
        self.assertGreater(g["xy_gain_lead_mm"], 0)
        self.assertLess(g["gain_lead_mm"], 0)
        self.assertEqual(route_plan([job(4, 120, 120, [0, 10, 0])], CFG)[0]["route"], "skip")

    def test_unprojectable_first_choice_promotes_next_only(self):
        reader = Mock()
        reader.projected_points.return_value = [(10, 10), (45, 45)]
        for limit in (1, 2):
            config = routing_config(.002, HYBRID_PLAN_VERSION, early_limit=limit)
            jobs = [job(q, 165, 165 + q, [10, 10, 0]) for q in range(4)]
            skipped = []
            references = [MarkerError("overlap")] + ["ref"] * limit
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as tmp, \
                    patch("eval.pick_vlm_plan._load_image"), \
                    patch("eval.pick_vlm_plan._store_url", return_value="sha"), \
                    patch("eval.pick_vlm_plan.render_reference", side_effect=references):
                result = _route_and_mark(jobs, config, reader, {j["window_id"]: {} for j in jobs},
                                         Path(tmp), skipped, True)
                self.assertEqual([j["id"] for j in result], ["1", "2", "3"])
                self.assertEqual(skipped[0]["reason"], "overlap")
                self.assertEqual([j["geometry"] for j in result], route_plan(result, config))
                self.assertEqual([j["id"] for j in result if "reference" in j], ["1", "2"][:limit])

    def test_pilot_preserves_phase_shares_without_promoting_deferred_jobs(self):
        rows = []
        for ep in range(4):
            for q in range(10):
                d = 170 if q < 4 else 140 if q < 7 else 100
                rows.append(dict(job(q, d, d, [10, 10, 0], episode=f"src:demo_{ep}"),
                                 steps_to_close=60-5*q, variant="layout"))
        reader = Mock()
        reader.start_context.side_effect = lambda r: r["start_context"]
        sample = _pilot(rows, 10, 7, reader, {j["window_id"]: j for j in rows},
                        {"layout": ["target", "other"]}, CFG)
        actual = route_plan(sample, CFG)
        self.assertEqual(Counter(g["phase"] for g in actual if g["route"] == "vlm"),
                         {"early": 1, "middle": 1})
        full = {j["window_id"]: g for j, g in zip(rows, route_plan(rows, CFG))}
        self.assertTrue(all(full[j["window_id"]] == g for j, g in zip(sample, actual)))
