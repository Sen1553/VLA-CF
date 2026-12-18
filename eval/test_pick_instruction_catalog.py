"""Metadata-only checks of Object, Spatial and OOD prompt resolution."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from eval.pick_instruction_catalog import candidate_ids, catalog_for_episode, scene_variant_id


def _episodes(suite):
    root = Path(__file__).resolve().parents[1] / "libero" / "libero"
    metadata = root / "conditions" / "metadata" / ("libero_cf_" + suite + ".json")
    for key, spec in json.loads(metadata.read_text(encoding="utf-8"))["tasks"].items():
        source = spec["original_training"]
        prompt = Path(key).stem.split("-")[-1].replace("_", " ")
        yield SimpleNamespace(attrs={
            "task_spec_json": json.dumps(spec), "task_key": key,
            "scene_id": source["suite"] + "/" + source["task"],
            "bddl_file_content": (root / "bddl_files" / key).read_text(encoding="utf-8"),
            "original_prompt": prompt, "collection_prompt": prompt,
            "requested_object_id": spec["following_condition"].split()[1],
        })


class InstructionCatalogTest(unittest.TestCase):
    def test_same_layout_can_share_different_instructions_without_crossing_ood_variants(self):
        for suite, expected_layouts in (("object", 10), ("spatial", 10), ("ood", 15)):
            layouts = {}
            for group in _episodes(suite):
                prompts = catalog_for_episode(group)
                key = scene_variant_id(group)
                self.assertEqual(prompts[group.attrs["requested_object_id"]], group.attrs["original_prompt"])
                self.assertEqual(len(set(prompts.values())), len(prompts))
                self.assertEqual(prompts, layouts.setdefault(key, prompts))
                self.assertEqual(set(prompts), set(candidate_ids(group)))
                if suite == "object":
                    self.assertEqual(key, group.attrs["scene_id"])
            self.assertEqual(len(layouts), expected_layouts)

    def test_spatial_uses_explicit_instance_not_original_bddl_goal(self):
        group = list(_episodes("spatial"))[6]
        prompts = catalog_for_episode(group)
        self.assertIn("black bowl on the ramekin", prompts["akita_black_bowl_1"])
        self.assertIn("black bowl on the cookie box", prompts["akita_black_bowl_2"])
        group.attrs.update(requested_object_id="akita_black_bowl_1",
                           collection_prompt="take the bowl from the ramekin")
        self.assertEqual(catalog_for_episode(group), prompts)

    def test_ood_uses_replacement_occupants_for_relative_instructions(self):
        groups = list(_episodes("ood"))
        for task, bowl, relation in (
                (2, 1, "between the plate and the coke can"),
                (2, 2, "next to the coke can"),
                (3, 2, "next to the coke can"),
                (8, 1, "next to the beer"),
                (15, 2, "next to the banana")):
            with self.subTest(task=task, bowl=bowl):
                prompts = catalog_for_episode(groups[task - 1], include_override=False)
                self.assertEqual(prompts["akita_black_bowl_{}".format(bowl)],
                                 "pick up the black bowl {} and place it on the plate".format(relation))

    def test_unknown_or_ambiguous_anchor_cannot_supply_a_description(self):
        group = list(_episodes("ood"))[1]
        bddl = group.attrs["bddl_file_content"]
        for invalid in (
                bddl.replace("main_table_ramekin_region", "main_table_other_region"),
                bddl.replace("main_table_box_region", "main_table_ramekin_region"),
                bddl.replace("(On cookies_1 ", "(On coke_2 ")):
            group.attrs["bddl_file_content"] = invalid
            self.assertNotIn("akita_black_bowl_1", catalog_for_episode(group))
            self.assertNotIn("akita_black_bowl_2", catalog_for_episode(group))

    def test_duplicate_descriptions_cannot_be_reintroduced_by_original_prompt(self):
        group = list(_episodes("spatial"))[9]
        group.attrs["bddl_file_content"] = group.attrs["bddl_file_content"].replace(
            "main_table_next_to_plate_region", "main_table_next_to_ramekin_region")
        self.assertNotIn("akita_black_bowl_1", catalog_for_episode(group))
        self.assertNotIn("akita_black_bowl_2", catalog_for_episode(group))

    def test_missing_layout_requires_distinct_explicit_instruction(self):
        # An explicit, distinct instruction can supply a missing mapping.
        group = list(_episodes("ood"))[1]
        group.attrs["bddl_file_content"] = ""
        group.attrs.update(requested_object_id="akita_black_bowl_1",
                           collection_prompt="pick up the black bowl and place it on the plate")
        self.assertNotIn("akita_black_bowl_1", catalog_for_episode(group))
        group.attrs["collection_prompt"] = "pick up the black bowl between the plate and the ramekin"
        self.assertNotIn("akita_black_bowl_1", catalog_for_episode(group))
        group.attrs["collection_prompt"] = "pick up the black bowl between the plate and the coke can"
        self.assertEqual(catalog_for_episode(group)["akita_black_bowl_1"], group.attrs["collection_prompt"])
        self.assertNotIn("akita_black_bowl_2", catalog_for_episode(group))

    def test_minimal_object_source_needs_no_bddl(self):
        group = SimpleNamespace(attrs={"scene_id": "legacy", "task_spec_json": json.dumps({
            "conditions": ["in milk_1 basket_1_contain_region", "in ketchup_1 basket_1_contain_region"]})})
        self.assertEqual(scene_variant_id(group), "legacy")
        self.assertEqual(catalog_for_episode(group)["milk_1"], "pick up the milk and place it in the basket")
        group.attrs.update(requested_object_id="ketchup_1",
                           collection_prompt="pick up the milk and place it in the basket")
        with self.assertRaisesRegex(ValueError, "multiple instances"):
            catalog_for_episode(group)


if __name__ == "__main__":
    unittest.main()
