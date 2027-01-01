"""Verify the fixed prompt triples against local task descriptions, without LIBERO."""

from copy import deepcopy
import unittest

from eval import cf19_online as cf
from eval.cf19_dev_prompts import candidates, DEV_TASKS


class DevPromptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = cf.catalog()

    def test_only_matching_online_development_tasks(self):
        self.assertEqual(set(DEV_TASKS), {k for k, s in self.specs.items() if s["role"] == "online_dev"})
        for task in DEV_TASKS:
            spec = self.specs[task]
            ids, prompts = candidates(task, spec)
            self.assertEqual(len(set(ids)), 3)
            self.assertEqual(len(set(prompts)), 3)
            self.assertEqual(prompts[0], spec["prompt"])
            self.assertEqual(ids[0], spec["target"])
            self.assertEqual(ids[1], spec["spec"]["original_training"]["condition"].split()[1])
        for task in ("object01", "unknown"):
            with self.assertRaises(ValueError):
                candidates(task, self.specs["object02"])
        with self.assertRaises(ValueError):
            candidates("ood15", self.specs["spatial15"])
        with self.assertRaises(ValueError):
            candidates("object02", dict(self.specs["object02"], role="final_test"))

    def test_object02_matches_existing_diagnostic(self):
        self.assertEqual(candidates("object02", self.specs["object02"]), (
            ["butter_1", "cream_cheese_1", "tomato_sauce_1"],
            ["pick up the " + n + " and place it in the basket"
             for n in ("butter", "cream cheese", "tomato sauce")]))

    def test_replaced_objects_and_shared_bowls(self):
        for task, names in (
                ("ood10", ("apple", "black bowl next to the plate", "ramekin")),
                ("ood15", ("banana", "black bowl next to the plate", "black bowl next to the banana")),
                ("spatial10", ("black bowl next to the ramekin", "black bowl next to the plate", "ramekin")),
                ("spatial15", ("ramekin", "black bowl next to the plate", "black bowl next to the ramekin"))):
            ids, prompts = candidates(task, self.specs[task])
            self.assertEqual(prompts, ["pick up the " + n + " and place it on the plate" for n in names])
            self.assertEqual(ids[1], "akita_black_bowl_1")
        for task in ("spatial10", "spatial15"):
            self.assertEqual(set(candidates(task, self.specs[task])[0]),
                             {"akita_black_bowl_1", "akita_black_bowl_2", "glazed_rim_porcelain_ramekin_1"})

    def test_reject_missing_competitor_or_changed_prompt(self):
        spec = deepcopy(self.specs["ood15"])
        spec["spec"]["conditions"].remove("on akita_black_bowl_2 plate_1")
        with self.assertRaisesRegex(ValueError, "three distinct"):
            candidates("ood15", spec)
        with self.assertRaisesRegex(ValueError, "instruction"):
            candidates("spatial15", dict(self.specs["spatial15"], prompt=self.specs["spatial10"]["prompt"]))


if __name__ == "__main__":
    unittest.main()
