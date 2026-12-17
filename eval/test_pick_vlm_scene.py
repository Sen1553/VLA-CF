"""Offline checks for scene context and blind comparisons."""

import unittest

from eval.pick_vlm_scene import inventory_text, review_inventory, scene_inventory


class InventoryTest(unittest.TestCase):
    def test_ood_replacement_and_non_candidate_background(self):
        # In this actual scene, the cup occupies a region named after a ramekin.
        task = "libero_cf_ood/05-pick_up_the_cup_and_place_it_on_the_plate.bddl"
        inv = review_inventory(task, ["cup_1", "akita_black_bowl_1"])
        self.assertEqual(inv["objects"], {"black bowl": 2, "cup": 1, "cookie box": 1, "plate": 1})
        self.assertEqual(inv["fixtures"], {"table": 1, "flat stove": 1, "wooden cabinet": 1})
        self.assertNotIn("ramekin", inventory_text(inv))

    def test_spatial_counts_and_no_original_order_or_goal(self):
        task = "libero_cf_spatial/10-pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.bddl"
        inv = review_inventory(task, ["akita_black_bowl_1", "akita_black_bowl_2"])
        self.assertEqual(inv["objects"], {"black bowl": 2, "cookie box": 1, "plate": 1, "ramekin": 1})
        text = inventory_text(inv)
        self.assertNotIn("next to", text)
        self.assertNotIn("_1", text)
        self.assertNotIn("pick up", text)

    def test_object04_and_inventory_order_independent_of_candidates(self):
        task = "libero_cf_object/04-pick_up_the_salad_dressing_and_place_it_in_the_basket.bddl"
        inv = review_inventory(task, ["bbq_sauce_1", "salad_dressing_1"])
        self.assertEqual(sum(inv["objects"].values()), 7)
        self.assertEqual(inv["objects"]["basket"], 1)
        self.assertEqual(inv, review_inventory(task, ["chocolate_pudding_1", "ketchup_1"]))
        names = ["salad_dressing_1", "basket_1"]
        clean = scene_inventory(names, "")
        self.assertEqual(clean, scene_inventory(names[::-1], """
            (:objects salad_dressing_1 - salad_dressing ; not a goal
                      basket_1 - basket)
            (:language pick up the salad dressing) (:obj_of_interest salad_dressing_1)
            (:goal (On cup_1 plate_1))
        """))

    def test_invalid_inputs_do_not_produce_misleading_scene(self):
        with self.assertRaisesRegex(ValueError, "disagree"):
            scene_inventory(["cup_1"], "(:objects cup_1 - cup apple_1 - apple)")
        with self.assertRaises(ValueError):
            review_inventory("../fake.bddl", ["cup_1"])
        with self.assertRaises(ValueError):
            scene_inventory(["cup_1", "cup_1"], "")
        with self.assertRaises(ValueError):
            inventory_text({"objects": {"cup_1": 2}, "fixtures": {}})


if __name__ == "__main__":
    unittest.main()
