"""Small offline fixtures for CF19 online scoring, without LIBERO or JAX."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from eval.cf19_metrics import summarize


def episode(task="object02", init=0, arm="baseline", scene="source", pick="correct", **changes):
    valid = pick is not None
    row = dict(arm=arm, task=task, init=init, scene=scene, group=f"{scene}/{init}",
               observation=f"hash{init}" if valid else None, key=init if valid else None,
               prompt="pick " + task, target=task, status="valid" if valid else "invalid_initial",
               pick=pick, success=(pick == "correct") if valid else None,
               touch=True if valid else None, guided_steps=0 if arm == "baseline" or not valid else 20,
               first_xy=[[0., 0.]]*5 if valid else [], picked=task if pick == "correct" else None,
               directory="rollouts/dummy")
    row.update(changes)
    return row


class MetricsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "summary"

    def report(self, rows):
        with redirect_stdout(io.StringIO()):
            return summarize(rows, self.output)

    def test_paired_arms_and_exclusions(self):
        names = ["baseline", "full_s3_h0", "aligned_s3_h0", "aligned_s2_h0"]
        outcomes = [["wrong", "correct", "no_pick", None], ["wrong", "correct", "wrong", None],
                    ["correct", "wrong", "correct", None], ["ambiguous", "wrong", "correct", None]]
        rows = [episode(init=i, arm=name, pick=pick, touch=None if i in (0, 3) else True)
                for name, picks in zip(names, outcomes) for i, pick in enumerate(picks)]
        report = self.report(list(reversed(rows)))
        self.assertEqual(report, json.loads((self.output / "summary.json").read_text(encoding="utf-8")))
        self.assertEqual(report["invalid_initial"], 1)
        self.assertIsNone(report["bootstrap"])
        base = report["overall"]["baseline"]
        self.assertEqual((base["n"], base["no_pick"], base["touch_n"], base["touch"]), (3, 1/3, 2, 1))
        self.assertEqual(report["overall"]["aligned_s2_h0"]["ambiguous"], 1/3)
        comp = report["comparisons"]
        self.assertNotIn("full_s3_h0_to_aligned_s2_h0", comp)
        self.assertAlmostEqual(comp["full_s3_h0_to_aligned_s3_h0"]["pick_delta_pp"], 100/3)
        change = comp["baseline_to_aligned_s3_h0"]
        self.assertEqual([change[k] for k in ("gains", "losses", "wrong_to_correct", "correct_to_wrong")],
                         [2, 1, 1, 1])
        for name, expected in (("episodes", 16), ("by_task", 4), ("by_suite", 4)):
            with (self.output / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), expected)

    def test_pair_mismatch_is_not_dropped(self):
        base, guided = episode(), episode(arm="aligned")
        for field in ("scene", "group", "observation", "key", "prompt", "target", "status"):
            other = dict(guided, **{field: {"key": 99, "status": "invalid_initial"}.get(field, "other")})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.report([base, other])
        for rows in ([base, guided, guided], [base, guided, episode(init=1)], [guided],
                     [base, dict(guided, status="error")], [episode(pick=None)]):
            with self.assertRaises(ValueError):
                self.report(rows)
        self.assertFalse(self.output.exists())

    def test_hierarchical_aggregation(self):
        # Scene A has two tasks with rates 1 and 1/2, B has one task with rate 0.
        rows = [episode("spatial10", scene="A"), episode("spatial15", scene="A"),
                episode("spatial15", 1, scene="A", pick="no_pick"),
                episode("spatial05", scene="B", pick="wrong")]
        result = self.report(rows)
        self.assertAlmostEqual(result["by_scene"]["A"]["baseline"]["pick"], .75)
        self.assertAlmostEqual(result["overall"]["baseline"]["pick"], .375)
        self.assertAlmostEqual(result["task_macro"]["baseline"]["pick"], .5)
        self.assertAlmostEqual(result["pooled"]["baseline"]["pick"], .5)
        self.assertEqual(result["instruction_swaps"]["spatial10_spatial15"]["n"], 1)
        self.assertAlmostEqual(result["by_suite"]["spatial"]["baseline"]["pick"], .375)

    def test_spatial_same_observation_and_different_instructions(self):
        rows = [episode(t, i, a, pick="wrong" if t == "spatial12" and a == "baseline" else "correct")
                for a in ("baseline", "aligned") for t in ("spatial04", "spatial12") for i in range(4)]
        for r in rows:
            if r["task"] == "spatial04" and r["init"] > 0:
                r[("observation", "key", "group")[r["init"]-1]] = 99
        pair = self.report(rows)["instruction_swaps"]["spatial04_spatial12"]
        self.assertEqual(pair["n"], 1)
        self.assertEqual(pair["excluded"], {"1": ["observation"], "2": ["key"], "3": ["group"]})
        self.assertEqual(pair["arms"]["baseline"]["rate"], 0)
        self.assertEqual(pair["arms"]["aligned"]["both_correct"], 1)

    def test_bootstrap_resamples_paired_scenes(self):
        rows = [episode(f"object{i:02d}", arm=a, scene=str(i // 2),
                        pick="correct" if a == "aligned" else "wrong")
                for i in range(16) for a in ("baseline", "aligned")]
        result = self.report(rows)
        self.assertEqual(result["bootstrap"]["n"], 8)
        comp = result["comparisons"]["baseline_to_aligned"]
        self.assertEqual(comp["pick_ci95_pp"], [100, 100])
        self.assertEqual(comp["no_pick_ci95_pp"], [0, 0])


if __name__ == "__main__":
    unittest.main()
