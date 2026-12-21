"""Replay ablation checks with deterministic controller dynamics and real HDF5 indices."""

import contextlib
import io
import json
import unittest

import numpy as np

from eval import ablate_pick_guidance as ablate
from eval import replay_pick_guidance as player
from eval import test_replay_pick_guidance as fixtures
from pick_scorer.common import read_json, read_jsonl
from pick_scorer.guidance_actions import perturbations, window_rng


class AblationTest(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ReplayTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.direct()
        self.fx = fixture
        self.row = r = fixture.row
        self.work = fixture.plan.parent / "experiment"
        self.votes = fixture.plan.parent / "votes.jsonl"
        self.vote = dict(a=r["distractor_object_id"], b=r["target_object_id"],
                         picked=r["target_object_id"], window_id=r["window_id"], result="accepted",
                         geometry=dict(phase="middle"), split="train")
        self.votes.write_text(json.dumps(self.vote) + "\n", encoding="utf-8")
        self.grad = np.arange(1., 16.).reshape(5, 3)
        self.grad[0, 1] = 0.
        r.update(step_norm=.05, xyz=dict(matched_norm=float(np.linalg.norm(self.grad)),
                                         alternate_norm=float(np.linalg.norm(-self.grad))))
        r["actions"] = perturbations(r["actions"]["original"], self.grad, -self.grad, .05, 1.,
                                     window_rng(r["seed"], r["window_id"]))

    def prepare(self):
        self.fx.play()
        return ablate.prepare(self.fx.plan, self.fx.out, self.work, votes=self.votes)

    def test_end_to_end_projection_matches_direct_gradients_and_paired_summary(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.prepare()
            for name, (axes, steps, budget) in ablate.CONFIGS.items():
                if name == "xyz05":
                    continue
                inp = self.work / (name + ".jsonl")
                row, = read_jsonl(inp)
                cmd = row["actions"]
                for key, grad in (("matched", self.grad), ("alternate", -self.grad)):
                    orig = np.asarray(cmd["original"])
                    raw = grad[:steps, :len(axes)]
                    expected = np.zeros_like(orig)
                    expected[:steps, :len(axes)] = raw * budget / np.linalg.norm(raw)
                    np.testing.assert_allclose(np.asarray(cmd[key]) - orig, expected, atol=1e-12, rtol=0)
                    rand = np.asarray(cmd[key + "_random"]) - orig
                    self.assertAlmostEqual(np.linalg.norm(rand), budget)
                    self.assertFalse(rand[steps:].any())
                    self.assertFalse(rand[:, len(axes):].any())
                player.replay(self.fx.pref, inp, self.work / (name + ".json"), env_factory=fixtures.ReplayEnv)
            results = ablate.summarize(self.work)
        self.assertEqual(read_json(self.work / "summary.json")["pending"], [])
        factor = [r for r in results if r["pool"] == "factor"]
        self.assertEqual(len(factor), len(ablate.CONFIGS))
        for r in factor:
            self.assertEqual(r["collection_branch"], "alternate")
            report = read_json(self.work / (r["config"] + ".json"))
            self.assertAlmostEqual(r["gain_mm"], report["overall"]["alternate"]["mean_relative_gain_mm"])
        self.assertTrue((self.work / "summary.csv").is_file())

    def test_excludes_clipped_or_corrupted_directions(self):
        self.row["actions"]["matched"][0][0] *= .99
        with self.assertRaises(ValueError):
            ablate._directions(self.row)

    def test_old_v2_reports_reuse_verified_plans_without_rewriting_results(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.prepare()
            originals = {}
            for name in ("xy05", "xy05_k1", "xy05_k3", "xyz20"):
                path = self.work / (name + ".json")
                report = player.replay(self.fx.pref, self.work / (name + ".jsonl"), path,
                                       env_factory=fixtures.ReplayEnv)
                del report["guidance_axes"], report["guidance_steps"]
                path.write_text(json.dumps(report), encoding="utf-8")
                originals[path] = path.read_bytes()
            results = ablate.summarize(self.work)
        for path, data in originals.items():
            self.assertEqual(path.read_bytes(), data)
        modes = {(r["config"], r["axes"], r["k"]) for r in results if r["pool"] == "factor"}
        self.assertIn(("xy05_k1", "xy", 1), modes)
        self.assertIn(("xy05_k3", "xy", 3), modes)

    def test_legacy_inference_rejects_conflicts_missing_evidence_and_mask_violations(self):
        with contextlib.redirect_stdout(io.StringIO()):
            manifest = self.prepare()
            plan = self.work / "xy05_k1.jsonl"
            report = player.replay(self.fx.pref, plan, self.work / "xy05_k1.json",
                                   env_factory=fixtures.ReplayEnv)
        del report["guidance_axes"], report["guidance_steps"]
        row, = read_jsonl(plan)
        args = ("xy05_k1", manifest["plans"]["xy05_k1"]["sha256"],
                {row["pair_id"]: row}, manifest["provenance"])
        for change in (dict(guidance_axes="xy"), dict(guidance_steps=1),
                       dict(guidance_axes="xyz", guidance_steps=1), dict(replay_input_sha256="bad"),
                       dict(checkpoint_sha256="bad"), dict(validate_only=True), dict(step_norm=.1)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Wrong plan"):
                ablate._validate_report(dict(report, **change), *args)
        row["actions"]["matched"][1][0] += 1e-9
        with self.assertRaisesRegex(ValueError, "outside active"):
            ablate._validate_report(report, *args)

    def test_projected_zero_gradient_has_zero_random_step(self):
        g = np.zeros((5, 3))
        g[:, 2] = 1.
        actions = perturbations(np.zeros((5, 7)), g, -g, .1, 1., window_rng(7, "a"), guidance_axes="xy")
        self.assertTrue(all(v == actions["original"] for v in actions.values()))

    def test_rejects_unrelated_phase_and_pilot_output(self):
        self.votes.write_text(json.dumps(dict(self.vote, a="third_object")), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.prepare()
        self.assertFalse(self.work.exists())
        self.votes.write_text(json.dumps(self.vote), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            ablate.prepare(self.fx.plan, self.fx.out, self.work, votes=self.votes)
        (self.work / "xy05.json").write_bytes(self.fx.out.read_bytes())
        with self.assertRaisesRegex(ValueError, "Wrong plan"), contextlib.redirect_stdout(io.StringIO()):
            ablate.summarize(self.work)

    def test_timing_uses_zero_for_inactive_windows(self):
        cases = {i: dict(source_id="s", trajectory_id=str(i), split_group_id=str(i)) for i in range(2)}
        values = {i: dict(gain_mm=v, initially_wrong=1, flipped_to_correct=1) for i, v in enumerate([.2, -.5])}
        out = ablate._group_stats("only_early", [0, 1], cases, values, {0})
        self.assertEqual(out["gain_mm"], .1)
        self.assertEqual(out["initially_wrong"], 2)
        self.assertEqual(out["flipped_to_correct"], 1)
        self.assertEqual(out["active_windows"], 1)


if __name__ == "__main__":
    unittest.main()
