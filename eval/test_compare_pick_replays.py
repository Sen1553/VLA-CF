"""Paired scorer comparisons using a deterministic replay environment."""

import contextlib
import copy
import io
import json
import unittest

import numpy as np

from eval import compare_pick_replays as comparison
from eval import test_replay_pick_guidance as fixtures
from pick_scorer.common import file_sha256, read_json, read_jsonl
from pick_scorer.guidance_actions import perturbations, window_rng


class CompareReplaysTest(unittest.TestCase):
    def setUp(self):
        fx = fixtures.ReplayTest()
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        fx.direct()
        root = fx.plan.parent
        self.a, self.b, self.output = (root / n for n in ("old.json", "new.json", "comparison.json"))
        row = fx.row
        for path, sign in ((self.a, -1), (self.b, 1)):
            fx.plan, fx.out = path.with_suffix(".jsonl"), path
            direction = np.zeros((5, 3))
            direction[:, 0] = sign
            row.update(step_norm=.05, guidance_axes="xy", guidance_steps=5,
                       checkpoint_sha256=("a" if path == self.a else "c") * 64)
            row["actions"] = perturbations(row["actions"]["original"], -direction, direction, .05, 1.,
                                            window_rng(row["seed"], row["window_id"]), guidance_axes="xy")
            fx.play()

    def compare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return comparison.compare(self.a, self.b, self.output)

    def test_legacy_plan_and_analytic_gain(self):
        old = read_json(self.a)
        del old["guidance_axes"], old["guidance_steps"]
        self.a.write_text(json.dumps(old), encoding="utf-8")
        manifest = dict(schema=comparison.ablate.SCHEMA, plans={"xy05": {"sha256": old["replay_input_sha256"]}},
                        phases={old["cases"][0]["pair_id"]: "middle"})
        self.a.with_name("manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        result = self.compare()
        self.assertEqual(result["coverage"]["paired"], 1)
        self.assertEqual(result["results"]["matched"]["all"]["paired"], 0)
        row = result["results"]["alternate"]["early_middle"]
        self.assertEqual(row["paired"], 1)
        for name, path in (("baseline", self.a), ("aligned", self.b)):
            summary = read_json(path)["overall"]["alternate"]
            self.assertAlmostEqual(row[name]["gain_mm"], summary["mean_relative_gain_mm"])
            self.assertAlmostEqual(row[name]["xy_gain_over_random_mm"], summary["mean_relative_xy_gain_over_random_mm"])
        change = row["aligned_minus_baseline"]
        self.assertGreater(change["xy_gain_mm"], 0)
        self.assertAlmostEqual(change["gain_mm"], row["aligned"]["gain_mm"] - row["baseline"]["gain_mm"])
        self.assertEqual(change["xy_gain_mm_paired"]["improved_initial_states"], 1)
        self.assertEqual(read_json(self.output)["coverage"], result["coverage"])
        with self.assertRaises(FileExistsError):
            self.compare()

    def test_reject_incompatible_measurements_or_same_checkpoint(self):
        original = read_json(self.b)
        with self.assertRaisesRegex(ValueError, "distinct scorer"):
            comparison.compare(self.a, self.a, self.output)
        for key, val in (("guidance_axes", "xyz"), ("step_norm", .2), ("seed", 43), ("split", "test"),
                         ("atol", .01), ("validate_only", True), ("checkpoint_sha256", "a" * 64)):
            self.b.write_text(json.dumps(dict(original, **{key: val})), encoding="utf-8")
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.compare()
        for update in (dict(split_group_id="other"), dict(collection_branch="matched"),
                       dict(status="skipped", reason="history_mismatch")):
            case = dict(original["cases"][0], **update)
            self.b.write_text(json.dumps(dict(original, cases=[case])), encoding="utf-8")
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.compare()
        original["cases"][0]["branches"]["original"]["endpoint_m"][0] += .003
        self.b.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Original replay changed"):
            self.compare()

    def test_label_slice_is_linked_to_the_same_models_and_matches(self):
        paths = []
        for replay in (self.a, self.b):
            report = read_json(replay)
            case, = report["cases"]
            data = {k: report[k] for k in ("checkpoint_sha256", "feature_cache_sha256", "preferences_fingerprint")}
            pair = sorted([case["target_object_id"], case["distractor_object_id"]])
            groups = dict(alternate=dict(pair_ids=[case["pair_id"]], pairs=1, mean_cosine=.7))
            gradients = dict(by_collection_branch=groups, labels=dict(axes="xy"), eps=1e-6,
                             instruction_swap=dict(both_prefer_own_fraction=1.))
            data.update(checkpoint_epoch=1, pair_set_sha256="same",
                        metrics=dict(split=report["split"], object_pair=dict(object_ids=pair),
                                     ablate_actions=False, gradient_alignment=gradients))
            paths.append(replay.with_suffix(".metrics.json"))
            paths[-1].write_text(json.dumps(data), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "does not match"):
                comparison.compare(self.a, self.b, self.output, evaluations=paths[::-1])
            result = comparison.compare(self.a, self.b, self.output, evaluations=paths)
        self.assertEqual(result["results"]["alternate"]["label_valid"]["paired"], 1)
        self.assertEqual(result["gradient_comparison"]["aligned"]["collection_wrong_cos"], .7)

    def test_missing_ids_and_partial_paired_coverage(self):
        for path in (self.b, self.a):
            plan = path.with_suffix(".jsonl")
            report = read_json(path)
            case = copy.deepcopy(report["cases"][0])
            row, = read_jsonl(plan)
            case.update(pair_id="extra", window_id="different", status="skipped", reason="baseline_mismatch")
            row.update(pair_id="extra", window_id="different")
            actions = row["actions"]
            grad = np.asarray(actions["matched"])[:, :3] - np.asarray(actions["original"])[:, :3]
            row["actions"] = perturbations(actions["original"], grad, -grad, .05, 1.,
                                            window_rng(row["seed"], row["window_id"]), guidance_axes="xy")
            with plan.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            report["cases"].append(case)
            report["replay_input_sha256"] = file_sha256(plan)
            path.write_text(json.dumps(report), encoding="utf-8")
            if path == self.b:
                with self.assertRaisesRegex(ValueError, "Incomplete pairing"):
                    self.compare()
        coverage = self.compare()["coverage"]
        self.assertEqual((coverage["planned"], coverage["paired"], coverage["excluded"]), (2, 1, 1))
        self.assertEqual(coverage["aligned_skipped"], {"baseline_mismatch": 1})

    def test_random_control_must_be_seeded_even_if_l2_matches(self):
        plan = self.b.with_suffix(".jsonl")
        row, = read_jsonl(plan)
        commands = row["actions"]
        commands["alternate_random"] = commands["matched"]
        plan.write_text(json.dumps(row) + "\n", encoding="utf-8")
        report = dict(read_json(self.b), replay_input_sha256=file_sha256(plan))
        self.b.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Random control"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
