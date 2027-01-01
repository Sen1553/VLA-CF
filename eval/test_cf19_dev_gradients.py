"""Offline integration checks for the two development-only diagnostic commands."""

from contextlib import ExitStack, nullcontext, redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval import cf19_dev_gradients as dev, object02_gradients as fixed
from pick_scorer.common import read_json


class DevelopmentDiagnostics(unittest.TestCase):
    def setUp(self):
        helpers = ExitStack()
        self.addCleanup(helpers.close)
        helpers.enter_context(redirect_stdout(io.StringIO()))
        self.root = Path(helpers.enter_context(tempfile.TemporaryDirectory()))
        self.base = self.root / "original"
        for folder in ("params", "assets"):
            (self.root / folder).mkdir()
        catalog = dev.cf.catalog()
        specs = {}
        for name in dev.DEV_TASKS:
            spec = catalog[name]
            text = (dev.cf.LIB / "bddl_files" / spec["task_key"]).read_text(encoding="utf-8")
            specs[name] = dict(spec, bddl=hashlib.sha256(text.encode()).hexdigest())
        self.plan = dict(schema=fixed.SCHEMA, seed=7, task=specs["object02"],
                         prompts=fixed.PROMPTS, object_ids=fixed.IDS, starts=[0, 15, 30], atol=1e-5,
                         matrix=np.tile(np.eye(2), (1, 5)).tolist(), models={"full": {"sha": "f"}, "aligned": {"sha": "a"}})
        helpers.enter_context(patch.object(fixed, "source_plan", return_value=(dict(tasks=specs), self.plan)))
        helpers.enter_context(patch.object(fixed, "_check_controller"))
        helpers.enter_context(patch.object(fixed, "_check_scene"))
        helpers.enter_context(patch("eval.collect_pick_data._check_linux_host"))
        helpers.enter_context(patch("eval.object02_fixed_replay.open_scene", side_effect=lambda *a: nullcontext(1)))
        helpers.enter_context(patch.object(fixed, "baseline", side_effect=self.baseline))
        self.capture = helpers.enter_context(patch("eval.object02_fixed_replay.capture", side_effect=self.frames))
        self.head = helpers.enter_context(patch.object(fixed, "FixedPromptGradients"))
        self.head.return_value.checkpoint_sha256 = dict(full="f", aligned="a")
        self.head.return_value.score.side_effect = self.infer

    def baseline(self, original, n, task="object02"):
        for init in range(n):
            traj = dict(pick_guidance=dict(queries=[{"step": s} for s in self.plan["starts"]],
                                           stop_step=None, split_group_id=f"{task}/{init}", init_state_id=init),
                        steps=[dict(action=[0.] * 7) for _ in range(35)])
            yield init, traj

    def frames(self, scene, spec, traj, starts, ids, atol):
        self.assertEqual(ids[0], spec["target"])
        return [dict(image=np.zeros((3, 3, 3), np.uint8), wrist_image=np.ones((3, 3, 3), np.uint8),
                     state=np.zeros(8), actions=np.zeros((5, 7)), start_eef=np.zeros(3), endpoint=np.zeros(3),
                     goals=np.array([[1., 0., 3.], [0., 1., 4.], [-1., 0., 5.]])) for t in starts]

    def swapped(self, *args):
        rows = self.frames(*args)
        for row in rows:
            row["original_image"] = row["image"]
            row["original_wrist_image"] = row["wrist_image"]
            row["image"] = row["image"] + 1
            row["goals"][[0, 2], :2] = row["goals"][[2, 0], :2]
        rows[-1] = dict(skip_reason="physical_divergence")
        return rows

    def infer(self, inputs, prompts):
        self.assertEqual(set(inputs), set(fixed.INPUTS))
        self.assertEqual(len(set(prompts)), 3)
        grad = np.repeat(np.array([[[1., 0.]], [[0., 1.]], [[-1., 0.]]]), 5, axis=1)
        return {head: dict(gradients=grad, scores=np.zeros(3)) for head in self.plan["models"]}

    def main(self, kind, stage, n=1):
        dev.main([kind, stage, "--n", str(n), "--pi", str(self.root),
                  "--work-dir", str(self.root / kind), "--original-dir", str(self.base)])

    def test_four_tasks_shared_scorer_and_resume(self):
        self.main("dev", "check")
        self.assertFalse((self.root / "dev").exists())
        for n in (1, 2, 2):
            self.main("dev", "prepare", n)
            self.main("dev", "score", n)
        self.main("dev", "summary", 2)
        self.assertEqual(self.capture.call_count, 8)
        self.assertEqual(self.head.call_count, 2)
        report = read_json(self.root / "dev/reports/n02/summary.json")
        self.assertEqual(set(report["tasks"]), set(dev.OTHERS))
        self.assertEqual(len(report["source_scenes"]), 1)
        for r in report["requested"]:
            self.assertEqual((r["states"], r["windows"], r["own_win"]), (2, 6, 1.))
            self.assertEqual(r["target"], report["tasks"][r["task"]]["plan"]["task"]["target"])

    def test_swap_reuses_original_skips_unpaired_and_protects_input(self):
        for stage in ("prepare", "score"):
            fixed.main([stage, "--work-dir", str(self.base), "--pi", str(self.root), "--n", "1"])
        before = {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}
        with patch("eval.object02_swap_replay.capture_swap", side_effect=self.swapped) as capture:
            for stage in ("check", "prepare", "score", "prepare", "score", "summary"):
                self.main("swap", stage)
            self.assertEqual(capture.call_count, 1)
        report = read_json(self.root / "swap/reports/n01/summary.json")
        self.assertEqual((report["original_windows"], report["windows"]), (3, 2))
        self.assertEqual(report["skipped"][0]["reason"], "physical_divergence")
        self.assertEqual(report["models"]["aligned"]["overall"]["prompts"]["butter"]["same_site_rate"], 1)
        self.assertEqual(before, {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()})

    def test_swap_rejects_different_original_image(self):
        fixed.main(["prepare", "--work-dir", str(self.base), "--n", "1"])
        def changed(*args):
            rows = self.swapped(*args)
            rows[0]["original_wrist_image"] *= 0
            return rows
        _, traj = next(self.baseline(None, 1))
        with patch("eval.object02_swap_replay.capture_swap", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Original wrist_image"):
                dev.paired_capture(self.base)(None, self.plan["task"], traj, self.plan["starts"],
                                              fixed.IDS, self.plan["atol"])


if __name__ == "__main__":
    unittest.main()
