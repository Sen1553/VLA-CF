"""Real preference indices and recorded arrays with a small deterministic simulator."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import h5py
import numpy as np

from eval import replay_pick_guidance as player
from eval.build_pick_preferences import Args, build_pick_preferences
from eval.test_build_pick_preferences import OBJECTS, write_source
from pick_scorer.common import file_sha256, preference_fingerprint
from pick_scorer.data import PairIndex


class ReplayEnv:
    def __init__(self, group, config):
        self.env = self
        self.control_freq = 20
        self.obj_body_id = {name: i for i, name in enumerate(OBJECTS)}
        self.robots = [SimpleNamespace(controller_config={})]
        self.sim = SimpleNamespace(data=SimpleNamespace(body_xpos=group["label_evidence/object_positions"][0]))
        self.positions, self.recorded = group["obs/ee_pos"][:], group["actions"][:]
        self.seeds, self.resets, self.closed = [], 0, False
        self.wait = config["num_steps_wait"]
        self.offset, self.stop = None, None

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        self.resets += 1
        self.t, self.delta = -self.wait, np.zeros(3)

    def set_init_state(self, state):
        np.testing.assert_equal(state, [1., 2.])
        return self._obs()

    def _obs(self):
        return {"robot0_eef_pos": self.positions[max(0, self.t)] + self.delta}

    def get_sim_state(self):
        return np.array([self.t + int(self.offset == (self.resets, self.t))])

    def step(self, action):
        if self.t < 0:
            np.testing.assert_equal(action, player.DUMMY_ACTION)
        else:
            self.delta += np.asarray(action[:3]) - self.recorded[self.t, :3]
        self.t += 1
        return self._obs(), 0, self.stop == (self.resets, self.t), {}

    def close(self):
        self.closed = True


class ReplayTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.pref, self.plan, self.out = root / "prefs", root / "plan.jsonl", root / "report.json"
        self.source = root / "source.hdf5"
        write_source(self.source)
        with h5py.File(self.source, "r+") as handle:
            handle.attrs["config_json"] = json.dumps({"num_steps_wait": 2, "max_steps": 30, "render_size": 16})
            for group in handle["data"].values():
                state = np.asarray([1., 2.])
                group.create_dataset("source_init_state", data=state)
                group.create_dataset("states", data=np.arange(16)[:, None])
                group.attrs.update(env_seed=12, control_freq=20, controller_config_json="{}",
                                   collection_prompt="pick up the ketchup and place it in the basket",
                                   requested_object_id="ketchup_1",
                                   pick_matches_prompt=int(group.attrs["actual_picked_object_id"] == "ketchup_1"),
                                   init_state_sha256=hashlib.sha256(state.astype("<f8").tobytes()).hexdigest())
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.source, output_dir=self.pref))
        index = PairIndex(self.pref, "validation")
        pair = next(p for p in index.pair_rows if p["pair_type"] == "instruction_swap"
                    and p["positive_target_object"] == "milk_1"
                    and index.windows[p["positive_window_id"]]["window_start"] == 5)
        w = index.windows[pair["positive_window_id"]]
        with h5py.File(self.source, "r") as handle:
            original = handle["data/" + w["trajectory_id"] + "/actions"][5:10].astype(np.float32)
        actions = {}
        for name, delta in zip(player.BRANCHES, (0, -.01, .01, -.01, .01, 0)):
            cmd = original.astype(float)
            cmd[0, 0] += delta
            if name == "random":
                cmd[0, 1] += .01
            actions[name] = cmd.tolist()
        self.row = dict(schema="pick_gradient_replay_v1", split="validation", step_norm=.01, xyz_limit=1., seed=7,
                        preferences_fingerprint=preference_fingerprint(self.pref),
                        source_sha256=file_sha256(self.source),
                        checkpoint_sha256="a" * 64, feature_cache_sha256="b" * 64,
                        pair_id=pair["pair_id"], actions=actions)
        for key in ("source_id", "trajectory_id", "window_id", "window_start", "phase", "split_group_id"):
            self.row[key] = w[key]
        for name, side in (("target", "positive"), ("distractor", "negative")):
            match = index.matches[pair[side + "_match_id"]]
            self.row[name + "_object_id"] = match["scoring_object_id"]
            self.row[name + "_prompt"] = match["scoring_prompt"]
        self.env = None

    def play(self, *, offset=None, stop=None, **kwargs):
        def factory(group, config):
            self.env = ReplayEnv(group, config)
            self.env.offset, self.env.stop = offset, stop
            return self.env
        self.plan.write_text(json.dumps(self.row) + "\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            return player.replay(self.pref, self.plan, self.out, env_factory=factory, **kwargs)

    def direct(self):
        # Different final step sizes require a separate random control per instruction.
        actions = self.row["actions"]
        self.row["schema"] = "pick_gradient_replay_v2"
        self.row["actions"] = {"original": actions["original"], "matched": actions["target"],
                               "alternate": actions["distractor"], "matched_random": actions["random"],
                               "alternate_random": np.asarray(actions["random"]).tolist()}
        self.row["actions"]["alternate"][0][0] -= .005
        self.row["actions"]["alternate_random"][0][1] -= .005

    def test_direct_effect_for_original_instruction_when_policy_picked_wrong_object(self):
        self.direct()
        report = self.play()
        self.assertEqual(report["schema"], "pick_guidance_replay_v2")
        self.assertEqual((report["guidance_axes"], report["guidance_steps"]), ("xyz", 5))
        self.assertEqual(self.env.resets, 5)
        self.assertEqual(report["cases"][0]["collection_branch"], "alternate")
        stats = report["overall"]
        self.assertEqual(stats["by_collection_branch"]["matched"]["pairs"], 0)
        self.assertEqual(stats["by_collection_branch"]["alternate"], stats["alternate"])
        for name, gain in (("matched", 10.), ("alternate", 5.)):
            self.assertAlmostEqual(stats[name]["mean_absolute_gain_mm"], gain)
            self.assertAlmostEqual(stats[name]["mean_relative_gain_mm"], 2 * gain)
            self.assertGreater(stats[name]["mean_absolute_gain_over_random_mm"], 0.)
            self.assertGreater(stats[name]["mean_relative_gain_over_random_mm"], 0.)
        self.assertEqual(stats, report["by_phase"][self.row["phase"]])

    def test_xy_prefix_still_executes_five_steps_and_reports_mode(self):
        self.direct()
        self.row.update(guidance_axes="xy", guidance_steps=1)
        validation = self.play(validate_only=True)
        self.assertEqual((validation["guidance_axes"], validation["guidance_steps"]), ("xy", 1))
        self.out = self.out.with_name("replay.json")
        report = self.play()
        self.assertEqual((report["guidance_axes"], report["guidance_steps"]), ("xy", 1))
        self.assertEqual(self.env.t, self.row["window_start"] + 5)
        self.assertEqual(report["overall"]["complete"], 1)
        self.assertAlmostEqual(report["overall"]["alternate"]["mean_absolute_gain_mm"], 5.)

    def test_rejects_malformed_or_mixed_guidance_before_limit(self):
        self.row.update(guidance_axes="xyz", guidance_steps=5)
        with self.assertRaisesRegex(ValueError, "v2"):
            self.play(validate_only=True)
        del self.row["guidance_axes"], self.row["guidance_steps"]
        self.direct()
        for invalid in (dict(guidance_axes="xy"), dict(guidance_steps=3),
                        dict(guidance_axes="yz", guidance_steps=3),
                        *(dict(guidance_axes="xyz", guidance_steps=k) for k in (True, 3., 0, 6, "1", None))):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "guidance_axes"):
                player._commands(dict(self.row, **invalid), np.asarray(self.row["actions"]["original"]))
        for change in (dict(guidance_axes="xy", guidance_steps=5), dict(guidance_axes="xyz", guidance_steps=3),
                       dict(step_norm=.02), dict(xyz_limit=.8)):
            second = dict(self.row, **change)
            self.plan.write_text(json.dumps(self.row) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Mixed guidance"):
                player.replay(self.pref, self.plan, self.out, limit=1, validate_only=True)
        self.assertFalse(self.out.exists())

    def test_mask_applies_to_guided_and_random_branches(self):
        self.direct()
        self.row.update(guidance_axes="xy", guidance_steps=3)
        recorded = np.asarray(self.row["actions"]["original"])
        for name in player.DIRECT_BRANCHES[1:]:
            for step, col in ((2, 2), (3, 0), (4, 1), (0, 3), (1, 6)):
                action = self.row["actions"][name][step]
                saved = action[col]
                action[col] += 1e-9  # A norm check alone would miss this change.
                with self.subTest(name=name, step=step, col=col), self.assertRaisesRegex(ValueError, "outside active"):
                    player._commands(self.row, recorded)
                action[col] = saved

    def test_direct_zero_step_and_exact_prompt_matching(self):
        self.direct()
        for key in ("alternate", "alternate_random"):
            self.row["actions"][key] = self.row["actions"]["original"]
        report = self.play()
        self.assertEqual(report["overall"]["alternate"]["mean_absolute_gain_over_random_mm"], 0.)
        self.assertEqual(player._collection_branch(self.row, self.row["target_prompt"]), "matched")
        self.assertIsNone(player._collection_branch(self.row, self.row["distractor_prompt"] + " "))
        case = dict(report["cases"][0], collection_branch=None)
        stats = player._summarize([case, report["cases"][0]], player.V2)
        self.assertEqual(stats["windows"], 1)
        self.assertEqual(stats["matched"]["pairs"], 2)
        self.assertEqual(stats["by_collection_branch"]["neither_pairs"], 1)
        self.assertEqual(stats["by_collection_branch"]["alternate"]["pairs"], 1)

    def test_direct_rejects_mixed_plans_and_mismatched_controls(self):
        old = json.dumps(self.row)
        self.direct()
        self.plan.write_text(old + "\n" + json.dumps(self.row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "schema"):
            player.replay(self.pref, self.plan, self.out, validate_only=True, limit=1)
        self.row["schema"] = "pick_gradient_replay_v1"
        with self.assertRaisesRegex(ValueError, "schema"):
            self.play(validate_only=True)
        self.row["schema"] = "pick_gradient_replay_v2"
        self.row["collection_branch"] = "matched"
        with self.assertRaisesRegex(ValueError, "Collection instruction"):
            self.play(validate_only=True)
        del self.row["collection_branch"]
        for key in ("matched_random", "alternate_random"):
            self.row["actions"][key][0][1] -= .001
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "random control"):
                self.play(validate_only=True)
            self.row["actions"][key][0][1] += .001

    def test_reset_and_replay_all_directions(self):
        result = self.play(limit=1, phase=self.row["phase"])
        self.assertEqual(self.env.resets, 6)
        self.assertEqual(self.env.seeds, [12] * 6)
        self.assertTrue(self.env.closed)
        self.assertEqual(result["overall"]["complete"], 1)
        self.assertEqual(result["by_phase"][self.row["phase"]], result["overall"])
        for key in ("target", "distractor", "contrastive", "reverse"):
            self.assertAlmostEqual(result["overall"][key]["mean_relative_gain_mm"], 20.)
            self.assertAlmostEqual(result["overall"][key]["mean_relative_xy_gain_mm"], 20.)
        self.assertGreater(result["overall"]["contrastive"]["mean_relative_gain_over_random_mm"], 0)
        self.assertEqual(result, json.loads(self.out.read_text(encoding="utf-8")))
        self.assertEqual(self.row["source_sha256"], file_sha256(self.source))
        with self.assertRaises(FileExistsError):
            self.play()

    def test_validate_only_never_loads_simulator(self):
        report = self.play(validate_only=True)
        self.assertIsNone(self.env)
        self.assertNotIn("overall", report)
        self.assertEqual(report["cases"][0]["status"], "validated")

    def test_one_branch_history_drift_invalidates_entire_group(self):
        result = self.play(offset=(3, 2))
        self.assertTrue(self.env.closed)
        self.assertEqual(result["overall"]["complete"], 0)
        self.assertEqual(result["overall"]["skipped"], {"history_mismatch": 1})
        self.assertNotIn("branches", result["cases"][0])

    def test_baseline_divergence_and_early_termination_are_reported(self):
        result = self.play(offset=(1, 9))
        self.assertEqual(result["overall"]["skipped"], {"baseline_mismatch": 1})
        self.out = self.out.with_name("second.json")
        result = self.play(stop=(4, 7))
        self.assertEqual(result["overall"]["skipped"], {"terminated_during_window": 1})
        self.assertEqual(result["cases"][0]["branch"], "contrastive")

    def test_input_identity_must_match_the_source_and_index(self):
        for key in ("source_sha256", "preferences_fingerprint", "split_group_id", "window_start",
                    "target_object_id", "distractor_prompt"):
            saved = self.row[key]
            self.row[key] = "tampered"
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.play(validate_only=True)
            self.row[key] = saved
        self.assertFalse(self.out.exists())

    def test_perturbation_and_random_control_integrity(self):
        for key, column, shift in (("original", 0, .1), ("target", 5, .1), ("target", 0, 1.5),
                                   ("distractor", 0, .1), ("contrastive", 0, .001),
                                   ("random", 1, -.001), ("reverse", 0, np.nan)):
            action = self.row["actions"][key][0]
            saved = action[column]
            action[column] += shift
            with self.subTest(key=key, column=column), self.assertRaises(ValueError):
                self.play(validate_only=True)
            action[column] = saved
        self.assertFalse(self.out.exists())

    def test_zero_perturbations_never_count_as_an_improvement(self):
        for name in player.BRANCHES:
            self.row["actions"][name] = self.row["actions"]["original"]
        summary = self.play()["overall"]
        self.assertEqual(summary["contrastive"]["positive_fraction"], 0)
        self.assertEqual(summary["contrastive"]["mean_relative_gain_over_random_mm"], 0)


if __name__ == "__main__":
    unittest.main()
