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
        return self.stage("plan", "--preferences-dir", self.v2, *args)

    def build(self, *args):
        return self.stage("build", "--output-dir", self.out, *args)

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
                self.assertAlmostEqual(x, 63.5 if obj == "milk_1" else 37.9, places=2)
                self.assertAlmostEqual(y, 63.5, places=2)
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
            # A third object can be listed neutrally but its collection prompt
            # and original role must not be revealed to the judge.
            self.assertIn("salad dressing x 1", parts[0]["text"])
            self.assertNotIn("pick up the salad dressing", text)
            n = sum(x["type"] == "image_url" for x in parts)
            j = jobs[i // 3]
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
        self.assertEqual(build_report(self.out, None)["labeled"], len(jobs))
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
        self.assertEqual(report["decisions"], {"tie": 2, "unknown": 2, "pick_conflict": 2, "order_disagreement": 2})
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
        report = self.build()
        self.assertEqual(report["paired_windows"], len(plan["jobs"]))
        self.assertEqual(Counter(p["pair_type"] for p in read_rows(self.out, "pairs")),
                         {"instruction_swap": len(plan["jobs"])})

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
