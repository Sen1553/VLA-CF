"""Paired evaluation on real collector files from the in-memory test environment."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py

from eval import collect_pick_data as collector
from eval import compare_pick_guidance as comparison
from eval.test_collect_pick_entrypoint import EntryClient, EntryHarness


class ComparePickGuidanceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.harness = EntryHarness(self.root)
        self.prompts = {"milk_1": "please lift the milk carton", "ketchup_1": "fetch ketchup"}
        self.base, self.guided = [], []
        self.collect(self.prompts)

    def collect(self, prompts):
        for guided, paths in ((False, self.base), (True, self.guided)):
            metadata = dict(seed=17, scene_id=None,
                            scorer_sha256="a" * 64, guidance_rng="per_query_v1", guidance_max_time=.5,
                            guidance_strength=.1 if guided else 0,
                            guidance="direct_xyz" if guided else "disabled")
            for obj, prompt in prompts.items():
                path = self.root / f"{guided}-{obj}.hdf5"
                paths.append(path)
                with patch.object(EntryClient, "get_server_metadata", return_value=metadata):
                    self.harness.run(collector.Args(
                        task_suite_name="libero-cf-object", task_ids=(1,), init_state_ids=(0, 1),
                        repeats_per_init=2, num_steps_wait=1, stable_steps=2, max_steps=6,
                        resize_size=2, render_size=2, replan_steps=5, output_path=path,
                        requested_object_id=obj, prompt_override=prompt))

    @staticmethod
    def update_server(path, **changes):
        with h5py.File(path, "r+") as handle:
            meta = json.loads(handle.attrs["server_metadata_json"])
            handle.attrs["server_metadata_json"] = json.dumps({**meta, **changes})

    @staticmethod
    def change_prompt(path, prompt):
        with h5py.File(path, "r+") as handle:
            config = json.loads(handle.attrs["config_json"])
            handle.attrs["config_json"] = json.dumps(dict(config, prompt_override=prompt))
            for group in handle["data"].values():
                group.attrs["collection_prompt"] = prompt

    def test_direct_single_target_cli_without_catalog(self):
        output = self.root / "one.json"
        self.update_server(self.guided[0], scene_id="libero_object/source_1")
        with redirect_stdout(io.StringIO()):
            comparison.main(["--baseline", str(self.base[0]), "--guided", str(self.guided[0]),
                             "--output", str(output)])
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["collection"]["scene_id"], "libero_object/source_1")
        self.assertEqual(result["prompts_by_target"], {"milk_1": self.prompts["milk_1"]})
        self.assertEqual(result["guided"]["guidance"], "direct_xyz")
        self.assertEqual(result["guided"]["episodes"], 4)
        self.assertEqual(result["guided"]["correct_pick_rate"], .5)
        self.assertEqual(result["delta_pp"], dict(correct_pick_rate=0, wrong_object_rate=0, no_pick_rate=0))
        self.assertNotIn("both_correct_rate", result["baseline"])

    def test_direct_axes_and_normalization_are_paired_including_baseline(self):
        for axes, normalization in (("xy", "unit"), ("xyz", "capped")):
            settings = dict(guidance_axes=axes, guidance_normalization=normalization,
                            guidance_stop="client_pick_complete_v1")
            for path in self.base + self.guided:
                self.update_server(path, guidance="direct_" + axes if path in self.guided else "disabled",
                                   **settings)
            result = comparison.compare(self.base, self.guided[::-1])
            self.assertEqual(result["guided"]["guidance"], "direct_" + axes)
            self.assertEqual(result["baseline"]["guidance"], "disabled")
            for k, v in settings.items():
                self.assertEqual(result["server"][k], v)
            self.update_server(self.base[1], guidance_normalization="unit" if normalization == "capped" else "capped")
            with self.assertRaisesRegex(ValueError, "settings"):
                comparison.compare(self.base, self.guided)

    def test_reject_incomplete_or_conflicting_modes(self):
        path = self.guided[0]
        self.update_server(path, guidance="direct_xy")
        with self.assertRaisesRegex(ValueError, "axes"):
            comparison.compare(self.base[:1], self.guided[:1])
        settings = dict(guidance="direct_xy", guidance_axes="xy", guidance_normalization="unit",
                        guidance_stop="client_pick_complete_v1")
        self.update_server(path, **settings)
        # The old baseline has no axes or normalization metadata.
        with self.assertRaisesRegex(ValueError, "settings"):
            comparison.compare(self.base[:1], self.guided[:1])
        for change in (dict(guidance="direct_xyz"), dict(guidance="contrastive_xyz"),
                       dict(guidance_axes="z"), dict(guidance_normalization="unknown"),
                       dict(guidance_stop="unknown")):
            with self.subTest(change=change):
                self.update_server(path, **{**settings, **change})
                with self.assertRaisesRegex(ValueError, "axes"):
                    comparison.compare(self.base[:1], self.guided[:1])
        self.update_server(self.base[0], guidance_axes="xy")
        with self.assertRaisesRegex(ValueError, "axes"):
            comparison.compare(self.base[:1], self.guided[:1])

    def test_three_targets(self):
        self.harness.conditions["libero_cf_object/task_1.bddl"].append("in basket_1 region")
        self.collect({"basket_1": "lift the basket"})
        result = comparison.compare(self.base, self.guided[::-1])
        self.assertEqual(result["guided"]["episodes"], 12)
        self.assertEqual(result["guided"]["prompt_groups"], 4)
        self.assertEqual(result["guided"]["all_correct_rate"], 0)
        self.assertEqual(result["delta_pp"]["all_correct_rate"], 0)
        self.assertNotIn("both_correct_rate", result["guided"])

    def test_legacy_contrastive_catalog(self):
        for path in self.base + self.guided:
            self.update_server(path, scene_id="libero_object/source_1", guidance_prompts=self.prompts,
                               guidance="contrastive_xyz" if path in self.guided else "disabled")
        report = comparison.compare(self.base, self.guided)
        self.assertEqual(report["guided"]["both_correct_rate"], 0)
        self.assertEqual(report["guided"]["guidance"], "contrastive_xyz")
        self.change_prompt(self.base[0], "a different instruction")
        with self.assertRaisesRegex(ValueError, "prompt"):
            comparison.compare(self.base, self.guided)

    def test_reject_changed_scene_or_prompt(self):
        self.update_server(self.guided[0], scene_id="different")
        with self.assertRaisesRegex(ValueError, "scene"):
            comparison.compare(self.base, self.guided)
        self.update_server(self.guided[0], scene_id=None)
        with self.assertRaisesRegex(ValueError, "matching targets"):
            comparison.compare(self.base[:1], self.guided[1:])
        with self.assertRaisesRegex(ValueError, "matching targets"):
            comparison.compare(self.base, self.guided[:1])
        self.change_prompt(self.guided[0], "a different instruction")
        with self.assertRaisesRegex(ValueError, "matching targets"):
            comparison.compare(self.base, self.guided)
        self.change_prompt(self.guided[0], self.prompts["ketchup_1"])
        with self.assertRaisesRegex(ValueError, "distinct prompts"):
            comparison.compare(self.base, self.guided)

    def test_cli_includes_no_picks_and_pairs_by_repeat(self):
        # The fake env always picks milk on init 0 and ketchup on init 1.
        for path, index, picked, reason in (
                (self.base[1], 1, "", "no_pick_timeout"),
                (self.guided[0], 3, "milk_1", "pick_complete"),
                (self.guided[1], 0, "", "ambiguous_pick"),
                (self.guided[1], 1, "ketchup_1", "pick_complete")):
            with h5py.File(path, "r+") as handle:
                handle[f"data/demo_{index}"].attrs.update(
                    end_reason=reason, pick_valid=bool(picked), actual_picked_object_id=picked,
                    pick_matches_prompt=1 if picked else -1)
        output = self.root / "comparison.json"
        args = list(map(str, ["--baseline", *self.base, "--guided", *reversed(self.guided), "--output", output]))
        with redirect_stdout(io.StringIO()):
            comparison.main(args)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["baseline"]["episodes"], 8)
        self.assertEqual(result["baseline"]["initial_states"], 2)
        self.assertEqual(result["baseline"]["prompt_pairs"], 4)
        self.assertEqual(result["baseline"]["wrong_object_rate"], .375)
        self.assertEqual(result["guided"]["no_pick_rate"], .125)
        self.assertEqual(result["guided"]["by_target"]["milk_1"]["correct_pick_rate"], .75)
        self.assertEqual(result["guided"]["both_correct_rate"], .50)
        self.assertEqual(result["delta_pp"], dict(correct_pick_rate=25, wrong_object_rate=-25,
                                                 no_pick_rate=0, both_correct_rate=50))
        with self.assertRaises(FileExistsError):
            comparison.main(args)

    def test_incompatible_metadata_or_targets(self):
        with self.assertRaisesRegex(ValueError, "distinct targets"):
            comparison.compare(self.base[:1] * 2, self.guided)
        with self.assertRaisesRegex(ValueError, "strength"):
            comparison.compare(self.guided, self.base)
        with h5py.File(self.guided[1], "r") as handle:
            original = json.loads(handle.attrs["server_metadata_json"])
        for key, value in (("seed", 1), ("guidance_rng", "other"), ("scorer_sha256", "b" * 64),
                           ("guidance_strength", .2), ("guidance_max_time", .8)):
            with self.subTest(key=key):
                with h5py.File(self.guided[1], "r+") as handle:
                    handle.attrs["server_metadata_json"] = json.dumps({**original, key: value})
                with self.assertRaises(ValueError):
                    comparison.compare(self.base, self.guided)

    def test_mismatched_noise_and_incomplete_episodes(self):
        path = self.guided[1]
        with h5py.File(path, "r+") as handle:
            handle["data/demo_0/source_init_state"][0] = 42
        with self.assertRaisesRegex(ValueError, "initial state"):
            comparison.compare(self.base, self.guided)
        with h5py.File(path, "r+") as handle:
            handle["data/demo_0/source_init_state"][0] = 0
            handle["data/demo_0"].attrs["num_samples"] = 7
        with self.assertRaisesRegex(ValueError, "query count"):
            comparison.compare(self.base, self.guided)
        with h5py.File(path, "r+") as handle:
            handle["data/demo_0"].attrs["num_samples"] = 2
            q = handle["data/demo_0/policy_queries/query_000000"]
            q.attrs["guidance_query_key"] = int(q.attrs["guidance_query_key"]) ^ 1
        with self.assertRaisesRegex(ValueError, "noise"):
            comparison.compare(self.base, self.guided)
        with h5py.File(path, "r+") as handle:
            handle["data/demo_0"].attrs["status"] = "interrupted"
        with self.assertRaisesRegex(ValueError, "outcome"):
            comparison.compare(self.base, self.guided)
        with h5py.File(path, "r+") as handle:
            del handle["data/demo_0"]
        with self.assertRaisesRegex(ValueError, "missing"):
            comparison.compare(self.base, self.guided)


if __name__ == "__main__":
    unittest.main()
