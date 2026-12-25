"""Offline end-to-end tests. All API votes are local test doubles."""

import contextlib
from collections import Counter
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np

from eval import build_vlm_preferences as vlm
from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_preference_dataset import PreferenceDataset
from eval.test_build_pick_preferences import write_source, read_rows
from eval.visualize_pick_windows import build_report
from pick_scorer.data import PairIndex


class VlmTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "picks.hdf5"
        self.v2 = self.root / "index"
        self.work = self.root / "pilot"
        self.out = self.root / "new" / "scorer"
        write_source(self.src)
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.src, output_dir=self.v2))
        env = mock.patch.dict(os.environ, {"VLM_API_KEY": "top-secret-token", "VLM_MODEL": "fixture",
                                          "VLM_ENDPOINT": "https://unit.invalid/v1/chat/completions"})
        env.start()
        self.addCleanup(env.stop)
        patch = mock.patch.object(vlm, "request_vote")
        self.vote = patch.start()
        self.addCleanup(patch.stop)

    def stage(self, name, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return vlm.main([name, "--work-dir", str(self.work), *map(str, args)])

    def plan(self, *args):
        return self.stage("plan", "--preferences-dir", self.v2, "--routing", "vlm", *args)

    def build(self, *args):
        return self.stage("build", "--output-dir", self.out, *args)

    def test_default_hybrid_only_queries_early_uncertainty_and_merges_sources(self):
        # The second reach descends between milk and ketchup. Its direction
        # distinguishes either one from the third, never-picked salad dressing.
        with h5py.File(self.src, "r+") as f:
            for g in f["data"].values():
                if g.attrs["actual_picked_object_id"] == "ketchup_1":
                    for key in ("obs/ee_pos", "state"):
                        g[key][5, :3] = [.2, -.12, .15]
                        g[key][10, :3] = [.2, -.12, .05]
        self._camera_fixture()
        plan = self.stage("plan", "--preferences-dir", self.v2, "--limit-per-task", 0,
                          "--mark-candidates", "--start-control", "--reverse-check")
        self.assertEqual(plan["routing"], "hybrid")
        self.assertNotEqual(plan["version"], vlm.VERSION)
        counts = plan["budget"]
        self.assertEqual(counts["by_phase"], {"initial_rule": 14, "initial_skip": 14,
                                             "early_rule": 7, "near_rule": 14, "early_vlm": 7})
        self.assertEqual(counts["requests"], 21)
        self.assertEqual(counts["all_vlm_requests"], 168)
        with self.assertRaisesRegex(ValueError, "Run label"):
            self.build()
        answers = []
        for j in plan["jobs"]:
            remote = j["geometry"]["route"] == "vlm"
            self.assertEqual("reference" in j, remote)
            if remote:
                a, b = ("A", "B") if j["a"] == j["picked"] else ("B", "A")
                choices = (a, b, "tie") if answers else ("tie", "tie", a)
                answers.extend({"choice": x, "reason": "test"} for x in choices)
        self.vote.side_effect = answers
        self.stage("label", "--max-requests", 1)
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.build()
        self.stage("label")
        self.stage("label")
        self.assertEqual(self.vote.call_count, 21)
        for call in self.vote.call_args_list:
            text = json.dumps(call.args[2])
            for private in ("delta_mm", "distance_ratio", "geometry", "initial_distance", "picked"):
                self.assertNotIn(private, text)
        report = self.build()
        self.assertEqual(report["decisions"], {"accepted": 41, "tie": 1, "geometry_abstained": 14})
        self.assertEqual(report["accepted_by"], {"rule": 35, "vlm": 6})
        self.assertEqual(report["pairing"]["counts"]["instruction_swap_pairs"], 41)
        self.assertGreater(report["pairing"]["counts"]["cross_trajectory_pairs"], 0)
        selected = {w["window_id"]: w for w in read_rows(self.out, "windows") if w["selected_for_training"]}
        mixed = [w for w in selected.values() if set(w["opponent_sources"].values()) == {"rule", "vlm"}]
        self.assertEqual(len(mixed), 6)
        for d in read_rows(self.out, "vlm_votes"):
            self.assertEqual(bool(d["votes"]), d["route"] == "vlm")
            if d["result"] == "tie":
                self.assertEqual(len(selected[d["window_id"]]["vlm_opponents"]), 1)
        ix = PairIndex(self.out, "train")
        self.assertTrue(ix.priority_sampling["enabled"])
        self.assertTrue(all("sampling" in r for r in ix.pair_rows))
        for pair in ix.pair_rows:
            if pair["pair_type"] == "cross_trajectory":
                self.assertEqual(pair["sampling"]["tier"], "weak")

    def test_plan_a_keeps_default_plan_and_resumes_two_early_opponents(self):
        # A vertical approach leaves two rivals at almost equal distances from the wrist.
        with h5py.File(self.src, "r+") as f:
            for g in f["data"].values():
                if g.attrs["actual_picked_object_id"] == "ketchup_1":
                    g["label_evidence/object_positions"][:, 2, :] = [.2, .113, 0]
                    for key in ("obs/ee_pos", "state"):
                        g[key][5, :3] = [.2, -.12, .15]
                        g[key][10, :3] = [.2, -.12, .05]
        self._camera_fixture()
        args = ("--preferences-dir", self.v2, "--mark-candidates", "--limit-per-task", 0)
        old_work = self.work
        old = self.stage("plan", *args)
        self.assertNotIn("early_limit", old["hybrid"])
        self.assertEqual(old["budget"]["requests"], 7)
        self.work = self.root / "plan_a"
        plan = self.stage("plan", *args, "--early-limit", 2)
        self.assertEqual(plan["hybrid"]["early_limit"], 2)
        self.assertEqual(plan["budget"]["requests"], 14)
        self.assertEqual(plan["budget"]["vlm_windows"], 7)
        self.assertEqual(vlm._plan(old_work), old)
        self.vote.assert_not_called()
        self.vote.return_value = {"choice": "tie", "reason": "test"}
        self.stage("label", "--max-requests", 2)
        self.stage("label")
        self.assertEqual(self.vote.call_count, 14)
        self.assertEqual(self.build()["decisions"]["tie"], 14)
        manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf8"))
        self.assertEqual(manifest["vlm"]["hybrid"]["early_limit"], 2)
        plan["hybrid"].pop("early_limit")
        (self.work / "plan.json").write_text(json.dumps(plan), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "routing decision"):
            self.stage("label")
        self.assertEqual(self.vote.call_count, 14)

    def test_early_limit_requires_v3_and_positive_count(self):
        for routing, limit in (("hybrid", 0), ("hybrid", -1), ("vlm", 2), ("hybrid-v2", 2)):
            with self.subTest(routing=routing, limit=limit), self.assertRaisesRegex(ValueError, "early-limit"):
                self.stage("plan", "--preferences-dir", self.v2, "--routing", routing, "--early-limit", limit)
        self.assertFalse(self.work.exists())
        self.vote.assert_not_called()

    def test_replay_verified_v1_keeps_original_votes_and_never_calls_api(self):
        from eval import pick_vlm_plan
        from eval.pick_hybrid import LEGACY_HYBRID_VERSION
        # Recreate the on-disk v1 contract, without modifying production defaults.
        with mock.patch.object(pick_vlm_plan, "HYBRID_PLAN_VERSION", LEGACY_HYBRID_VERSION), \
             mock.patch.object(pick_vlm_plan, "hybrid_config", return_value={"margin_m": .002, "near_ratio": .6}):
            plan = self.stage("plan", "--preferences-dir", self.v2, "--limit-per-task", 0)
        (self.work / "plan.json").write_text(json.dumps(plan), encoding="utf8")
        self.assertEqual(plan["budget"]["requests"], 7)
        self.vote.return_value = {"choice": "tie", "reason": "test"}
        self.stage("label")
        saved = {p: p.read_bytes() for p in self.work.rglob("*.json")}
        legacy = self.build()
        self.assertNotIn("pair_sampling", legacy)
        self.out = self.root / "replayed"
        replay = self.build("--replay-routing")
        self.assertEqual(replay["replay"]["new_requests"], 0)
        self.assertEqual(replay["budget"]["requests"], 0)
        self.assertEqual(replay["accepted_by"], {"rule": 49})
        self.assertTrue((self.work / "review_v2.html").exists())
        self.assertTrue(PairIndex(self.out, "train").priority_sampling["enabled"])
        self.assertEqual({p: p.read_bytes() for p in self.work.rglob("*.json")}, saved)
        self.assertEqual(self.vote.call_count, 7)
        next((self.work / "votes").glob("*.json")).write_text('{"signature":"changed"}')
        self.out = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "Cached vote"):
            self.build("--replay-routing")

    def test_local_only_without_credentials_or_session(self):
        with mock.patch.dict(os.environ, {"VLM_API_KEY": ""}):
            plan = self.stage("plan", "--preferences-dir", self.v2, "--limit-per-task", 1,
                              "--start-control", "--reverse-check")
            self.assertEqual(plan["budget"]["rule"], 2)
            self.assertEqual(plan["budget"]["requests"], 0)
            self.stage("label")
            self.assertFalse((self.work / "session.json").exists())
            self.assertEqual(self.build()["accepted_by"], {"rule": 2})
        self.vote.assert_not_called()

    def test_hybrid_tampered_route_rejected_before_label(self):
        plan = self.stage("plan", "--preferences-dir", self.v2, "--limit-per-task", 0)
        plan["jobs"][0]["geometry"]["route"] = "vlm"
        (self.work / "plan.json").write_text(json.dumps(plan), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "routing decision"):
            self.stage("label")
        self.vote.assert_not_called()

    def test_original_unrouted_plan_still_labels_all(self):
        self.plan("--limit-per-task", 1)
        plan = json.loads((self.work / "plan.json").read_text(encoding="utf8"))
        del plan["routing"], plan["budget"]
        for j in plan["jobs"]:
            del j["start_context"]["initial_distance_mm"], j["start_context"]["delta_mm"]
        (self.work / "plan.json").write_text(json.dumps(plan), encoding="utf8")
        self.vote.return_value = {"choice": "tie", "reason": "test"}
        self.stage("label")
        self.assertEqual(self.vote.call_count, 2)
        self.assertEqual(self.build()["decisions"], {"tie": 2})

    def _camera_fixture(self, camera_z=1.0):
        with h5py.File(self.src, "r+") as f:
            f.attrs["image_transform"] = "main_cf.py: raw[::-1,::-1], resize_with_pad, uint8; RGB HWC"
            for g in f["data"].values():
                g.attrs["model_file"] = ('<mujoco><worldbody><camera name="agentview" '
                                         'pos="0 0 {}" quat="1 0 0 0" fovy="90"/>'
                                         '</worldbody></mujoco>').format(camera_z)
                for key in ("image", "wrist_image"):
                    values = g[key][:, :1, :1]
                    del g[key]
                    g.create_dataset(key, data=np.tile(values, (1, 128, 128, 1)), compression="gzip")
        self.v2 = self.root / "with-camera"
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.src, output_dir=self.v2))

    def test_numbered_reference_order_control_and_clean_training_images(self):
        self._camera_fixture()
        plan = self.plan("--mark-candidates", "--start-control", "--reverse-check", "--limit-per-task", 6)
        self.assertTrue(plan["mark_candidates"])
        self.assertEqual(plan["skipped_references"], [])
        self.assertIn("1 → A", (self.work / "preview.html").read_text(encoding="utf8"))
        self.assertIn("salad dressing × 1", (self.work / "preview.html").read_text(encoding="utf8"))
        answers = []
        for job in plan["jobs"]:
            ref = job["reference"]
            self.assertEqual(ref["marker_ids"], [job["a"], job["b"]])
            self.assertEqual(ref["main_sha256"], job["frames"]["0"][0])
            self.assertNotEqual(ref["sha256"], ref["main_sha256"])
            for obj, (x, y) in zip(ref["marker_ids"], ref["pixel_xy"]):
                self.assertAlmostEqual(x, {"milk_1": 63.5, "ketchup_1": 37.9, "salad_dressing_1": 18.7}[obj], places=2)
                self.assertAlmostEqual(y, 44.3 if obj == "salad_dressing_1" else 63.5, places=2)
            votes = ("A", "B") if job["a"] == job["picked"] else ("B", "A")
            answers.extend({"choice": x, "reason": "evidence"} for x in (*votes, "tie"))
        self.vote.side_effect = answers
        self.stage("label", "--model", "gpt-6.3-astra")
        for i, call in enumerate(self.vote.call_args_list):
            mode = plan["modes"][i % 3]
            job = plan["jobs"][i // 3]
            payload = call.args[2]
            text = json.dumps(payload)
            for private in ("milk_1", "ketchup_1", "picked", "pixel_xy", "marker_ids", "demo_", "source_"):
                self.assertNotIn(private, text)
            content = payload["messages"][-1]["content"]
            self.assertIn("LIBERO scene inventory", content[0]["text"])
            self.assertIn("salad dressing x 1", content[0]["text"])
            self.assertIn("basket x 1", content[0]["text"])
            if mode == "motion":
                inventory = content[0]
            self.assertEqual(content[0], inventory)
            content = content[1:]
            marker = 2 if mode == "reverse" else 1
            self.assertIn("A = marker {}. B = marker {}.".format(marker, 3 - marker), content[1]["text"])
            self.assertEqual(json.loads(content[0]["text"])["A"], job["prompt_b" if marker == 2 else "prompt_a"])
            self.assertEqual(content[2]["image_url"]["url"], vlm.load_reference(self.work, job))
            raw = vlm.load_frames(self.work, job)
            expected = [img for t in ([0] if mode == "start" else job["offsets"]) for img in raw[t]]
            self.assertEqual([p["image_url"]["url"] for p in content[4::2]], expected)
        report = self.build()
        self.assertTrue(report["mark_candidates"])
        self.assertTrue(report["scene_inventory"])
        self.assertEqual(report["decisions"], {"accepted": len(plan["jobs"])})
        ds = PreferenceDataset(self.out)
        pid = next(iter(ds.pair_ids()))
        inputs = ds.load_pair(pid)["positive"]["inputs"]
        self.assertEqual(inputs["image"].shape, (128, 128, 3))
        self.assertEqual(len(np.unique(inputs["image"])), 1)
        self.assertNotIn("reference", inputs)
        self.assertNotIn("inventory", inputs)

    def test_reject_invalid_camera_and_no_silent_unmarked_fallback(self):
        with self.assertRaises(ValueError):
            self.plan("--mark-candidates")
        self.assertFalse(self.work.exists())
        self._camera_fixture(camera_z=0.1)
        with self.assertRaisesRegex(ValueError, "outside_frame"):
            self.plan("--mark-candidates")
        self.assertFalse(self.work.exists())
        self.vote.assert_not_called()

    def test_numbered_reference_integrity_before_sending(self):
        self._camera_fixture()
        job = self.plan("--mark-candidates", "--limit-per-task", 1)["jobs"][0]
        ref = job["reference"]
        ref["marker_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "candidate order"):
            vlm.load_reference(self.work, job)
        (self.work / "frames" / (ref["sha256"] + ".jpg")).write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "image changed"):
            self.stage("label")
        self.vote.assert_not_called()

    def test_blind_payload_cache_export_and_training_contract(self):
        plan = self.plan("--splits", "train", "validation", "--limit-per-task", 0,
                         "--reverse-check", "--start-control")
        self.vote.assert_not_called()
        jobs = plan["jobs"]
        self.assertTrue(jobs)
        self.assertEqual({j["split"] for j in jobs}, {"train", "validation"})
        self.assertEqual({j["picked"] == j["a"] for j in jobs}, {False, True})
        votes = []
        for j in jobs:
            a, b = (("A", "B") if j["picked"] == j["a"] else ("B", "A"))
            votes.extend({"choice": x, "reason": "<script>not HTML</script>"} for x in (a, b, "unknown"))
        self.vote.side_effect = votes
        self.stage("label", "--max-requests", 2)
        self.assertEqual(self.vote.call_count, 2)
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.build()
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "changed"):
            self.stage("label", "--model", "different")
        self.stage("label")
        self.stage("label")
        self.assertEqual(self.vote.call_count, len(votes))
        for i, call in enumerate(self.vote.call_args_list):
            payload = call.args[2]
            text = json.dumps(payload)
            for field in ("demo_", "source_", "top-secret-token", "actual_picked_object", "collection_prompt",
                          "milk_1", "ketchup_1", "salad_dressing_1", "split_group", "window_id"):
                self.assertNotIn(field, text)
            parts = payload["messages"][-1]["content"]
            # Even a never-picked object can be a candidate. Its original
            # role, geometry and the final pick must never reach the judge.
            self.assertIn("salad dressing x 1", parts[0]["text"])
            self.assertNotIn("relative_mm", text)
            self.assertNotIn("gain_mm", text)
            n = sum(x["type"] == "image_url" for x in parts)
            j = jobs[i // 3]
            self.assertEqual("pick up the salad dressing" in text, "salad_dressing_1" in (j["a"], j["b"]))
            self.assertEqual(n, 2 if i % 3 == 2 else 2 * len(j["offsets"]))
            self.assertEqual(json.loads(parts[1]["text"])["A"], j["prompt_b" if i % 3 == 1 else "prompt_a"])
        report = self.build("--max-cross-negatives", 2)
        self.assertEqual(report["decisions"], {"accepted": len(jobs)})
        self.assertNotIn("<script>", (self.work / "review.html").read_text(encoding="utf8"))
        self.assertFalse(any(b"top-secret-token" in p.read_bytes() for p in self.work.rglob("*.json")))
        ds = PreferenceDataset(self.out)
        self.assertEqual(len(ds.validate_sources(check_hash=True)), 1)
        self.assertTrue(ds.pair_ids(pair_type="cross_trajectory"))
        self.assertEqual(len(ds.pair_ids(pair_type="instruction_swap")), len(jobs))
        self.assertFalse(ds.pair_ids(split="test"))
        for s in ("train", "validation"):
            ix = PairIndex(self.out, s)
            self.assertEqual(ix.make_batch_indices(4, 1, 0).shape, (1, 4))
            for pid in ds.pair_ids(split=s)[:4]:
                data = ds.load_pair(pid)["positive"]["inputs"]
                self.assertEqual(set(data), {"image", "wrist_image", "state", "actions", "prompt"})
                self.assertEqual(data["actions"].shape, (5, 7))
        self.assertEqual(build_report(self.out, None)["labeled"], len({j["window_id"] for j in jobs}))
        self.assertEqual(report["pairing"]["scenes"]["object_scene"]["split_counts"]["train"]["negative_only_objects"],
                         ["salad_dressing_1"])
        self.assertTrue(all("pick_minus_rival_gain_mm" in d for d in read_rows(self.out, "vlm_votes")))
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(PreferenceDataset(self.v2).manifest["label_version"], "directional_approach_v2")

    def test_no_v2_fallback_on_abstention_and_disagreement(self):
        plan = self.plan("--limit-per-task", 8, "--reverse-check")
        choices = []
        for i, job in enumerate(plan["jobs"]):
            a, b = (("A", "B") if job["picked"] == job["a"] else ("B", "A"))
            choices.extend([("tie", "tie"), ("unknown", "unknown"), (a, a), (b, a)][i % 4])
        self.vote.side_effect = [{"choice": c, "reason": "evidence"} for c in choices]
        self.stage("label")
        report = self.build()
        self.assertEqual(report["decisions"], {"tie": 4, "unknown": 4, "pick_conflict": 4, "order_disagreement": 4})
        self.assertEqual(report["auto_labeled_windows"], 0)
        self.assertEqual(read_rows(self.out, "matches"), [])
        self.assertFalse(PreferenceDataset(self.out).pair_ids())

    def test_cache_tamper_and_invalid_response_never_create_labels(self):
        self.plan("--limit-per-task", 1)
        self.vote.return_value = {"choice": "C", "reason": "bad"}
        with self.assertRaises(ValueError):
            self.stage("label")
        self.assertFalse(list((self.work / "votes").glob("*.json")))
        self.vote.return_value = {"choice": "A", "reason": "evidence"}
        self.stage("label")
        next((self.work / "frames").glob("*.jpg")).write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "image changed"):
            self.build()

    def test_recover_geometric_abstentions_without_v2_active_classes(self):
        # Make two candidate centers coincide, just as in a stacked scene.
        with h5py.File(self.src, "r+") as f:
            for g in f["data"].values():
                pos = g["label_evidence/object_positions"]
                pos[:, 1, :2] = pos[:, 0, :2]
        self.v2 = self.root / "ambiguous"
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.src, output_dir=self.v2))
        self.assertFalse(PreferenceDataset(self.v2).pair_ids())
        plan = self.plan("--limit-per-task", 0)
        self.assertGreater(len(plan["jobs"]), 4)
        self.assertEqual({j["v2_status"] for j in plan["jobs"]}, {"abstained"})
        self.vote.side_effect = [{"choice": "A" if j["a"] == j["picked"] else "B", "reason": "fixture"}
                                 for j in plan["jobs"]]
        self.stage("label")
        report = self.build("--max-cross-negatives", 0)
        self.assertEqual(report["paired_windows"], len({j["window_id"] for j in plan["jobs"]}))
        self.assertEqual(Counter(p["pair_type"] for p in read_rows(self.out, "pairs")),
                         {"instruction_swap": len(plan["jobs"])})

    def test_single_real_outcome_only_explicit_wins_even_with_high_threshold(self):
        plan = self.plan("--limit-per-task", 1)
        self.assertEqual(len(plan["jobs"]), 2)
        # Approve only the never-picked rival, abstain on the other.
        self.vote.side_effect = [
            {"choice": ("A" if j["a"] == j["picked"] else "B")
             if "salad_dressing_1" in (j["a"], j["b"]) else "tie", "reason": "fixture"}
            for j in plan["jobs"]]
        self.stage("label")
        report = self.build()
        self.assertEqual(report["pairing"]["active_objects"]["object_scene"], [])
        self.assertEqual(report["pairing"]["counts"]["instruction_swap_pairs"], 1)
        self.assertEqual(report["pairing"]["counts"]["cross_trajectory_pairs"], 0)
        matches = read_rows(self.out, "matches")
        self.assertEqual(len(matches), 2)
        self.assertEqual([m["scoring_object_id"] for m in matches if m["match_label"] == 0], ["salad_dressing_1"])
        self.assertEqual(len(PairIndex(self.out, "train").pair_rows), 1)

    def test_excluded_episodes_and_first_close(self):
        with h5py.File(self.src, "r+") as f:
            f["data/demo_0/label_evidence/grasp_contact"][13, 1] = True
            f["data/demo_1/actions"][4, 6] = 1.
            f["data/demo_1/policy_queries/query_000000/actions"][4, 6] = 1.
        self.v2 = self.root / "filtered"
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(self.src, output_dir=self.v2))
        plan = self.plan("--limit-per-task", 0, "--splits", "train", "validation", "test")
        self.assertTrue(plan["jobs"])
        for job in plan["jobs"]:
            self.assertNotIn(job["window_id"].split(":")[1], ("demo_0", "demo_1"))
            self.assertLess(max(job["offsets"]), job["steps_to_close"])

    def test_api_is_explicit_and_requires_key(self):
        self.plan("--limit-per-task", 1)
        with mock.patch.dict(os.environ, {"VLM_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "VLM_API_KEY"):
                self.stage("label")
        self.vote.assert_not_called()
        with self.assertRaises(FileExistsError):
            self.plan()


if __name__ == "__main__":
    unittest.main()
