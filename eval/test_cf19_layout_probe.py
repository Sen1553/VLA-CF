"""Exercise ablation and best/last comparisons on paired synthetic Object02 frames."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from eval import cf19_layout_probe as probe
from eval import cf19_layout_online as online
from eval.test_object02_swap_metrics import _case
from eval.object02_gradients import IDS, PROMPTS


class AblationProbeTest(unittest.TestCase):
    def setUp(self):
        ref = dict(method="full", axes="xy", plan_id="train", model_sha256="J", eps=1e-6,
                   weight=.1, selection="preference", labels_sha256="old")
        records = {}
        for key in ("aligned", "A", "B", "C"):
            g = deepcopy(ref)
            if key != "aligned":
                g["labels_sha256"] = "new"
            if key in ("A", "C"):
                g["layout"] = dict(fraction=.25)
            if key in ("B", "C"):
                g["distractor_rho"] = .5
            records[key] = dict(training_config=dict(seed=7, gradient_alignment=g))
        self.records = records
        self.plan = dict(jacobian_sha="J", calibration="train")

    def test_shared_config_required(self):
        records, plan = self.records, self.plan
        probe.verify_heads(records, plan)
        records["C"]["training_config"]["gradient_alignment"]["distractor_rho"] = .3
        with self.assertRaisesRegex(ValueError, "hyperparameters"):
            probe.verify_heads(records, plan)

    def c_checkpoints(self):
        best = dict(self.records["C"], epoch=8, best_metric=.96, best_loss=.1, bad_epochs=0)
        last = dict(deepcopy(best), epoch=16, bad_epochs=8)
        return dict(aligned=dict(self.records["aligned"], epoch=29), C_best=best, C_last=last)

    def test_online_matches_offline_checkpoints(self):
        records = self.c_checkpoints()
        records["aligned"]["preferences_fingerprint"] = "fp"
        with tempfile.TemporaryDirectory() as tmp, patch.object(online, "validate_checkpoints", return_value=records):
            root = Path(tmp)
            (root/"C").mkdir()
            for name in ("ref.npz", "C/best.npz", "C/last.npz"):
                (root/name).write_bytes(name.encode())
            ref = dict(path=str((root/"ref.npz").resolve()), epoch=29, sha=online.cf.file_sha256(root/"ref.npz"))
            source = dict(models=dict(aligned=ref), fingerprint="fp")
            models = online.check_models(source, root)
            self.assertEqual(models["C_best"]["epoch"], 8)
            online.cf.write_json(root/"val_C.json", dict(checkpoint_epoch=8, checkpoint_sha256=models["C_last"]["sha"]))
            with self.assertRaisesRegex(ValueError, "C_best"):
                online.check_models(source, root)

    def test_compare_c_requires_consistent_checkpoints(self):
        records = self.c_checkpoints()
        probe.verify_heads(records, self.plan)
        records["C_last"]["epoch"] = 15
        with self.assertRaisesRegex(ValueError, "best epoch"):
            probe.verify_heads(records, self.plan)
        records = self.c_checkpoints()
        records["C_last"]["training_config"]["gradient_alignment"]["layout"]["fraction"] = .5
        with self.assertRaisesRegex(ValueError, "training settings"):
            probe.verify_heads(records, self.plan)
        with self.assertRaisesRegex(ValueError, "Wrong ablation"):
            probe.verify_heads(dict(records, C_last=self.records["A"]), self.plan)

    def test_compare_c_only_uses_three_heads_and_separate_output(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            paths = dict(aligned=probe.fixed.HEADS["aligned"], C_best=root / "C/best.npz",
                         C_last=root / "C/last.npz")
            (root / "object02_probe" / "n01").mkdir(parents=True)
            plan = dict(self.plan, prompts=PROMPTS)
            args = ["--work-dir", folder, "--pi", folder, "--compare-c", "--n", "1"]
            scorer = Mock(checkpoint_sha256={k: str(v) for k, v in paths.items()})
            with patch.object(probe.dev, "plans", return_value=({}, plan, {probe.dev.CONTROL: plan})), \
                    patch.object(probe.dev, "cases", return_value=[]), \
                    patch.object(probe.fixed, "_load", return_value={"source": "same"}), \
                    patch.object(probe, "validate_checkpoints", return_value=self.c_checkpoints()) as check, \
                    patch.object(probe, "file_sha256", side_effect=str), \
                    patch.object(probe, "_check_linux_host"), \
                    patch.object(probe, "FixedPromptGradients", return_value=scorer), \
                    patch.object(probe.object02_swap_metrics, "report") as report:
                probe.main(args)
            check.assert_called_once_with(paths)
            dest, saved, _, _ = report.call_args.args
            self.assertEqual(dest, root / "object02_probe_c" / "n01")
            self.assertEqual({k: v["epoch"] for k, v in saved["models"].items()},
                             {"aligned": 29, "C_best": 8, "C_last": 16})
            dest.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                probe.main(args)

    def test_recompute_with_same_actions_and_geometry(self):
        heads = dict.fromkeys(("aligned", "A", "B", "C"))
        plan = dict(models=heads, prompts=PROMPTS, object_ids=IDS, starts=[0, 15],
                    matrix=np.tile(np.eye(2), (1, 5)).tolist(), atol=1e-5)
        scorer = Mock()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            (root / "frames").mkdir()
            groups = []
            for swapped in (False, True):
                case = _case(swapped)
                frame = probe.fixed._paths(root, 0)[0]
                rows = case["windows"]
                arrays = {k: np.stack([w[k] for w in rows]) for k in ("actions",) + probe.fixed.EVIDENCE}
                np.savez(frame, **arrays, image=[0, 0], wrist_image=[0, 0], state=[0, 0])
                scorer.score.return_value = {k: dict(gradients=np.asarray(
                    rows[0]["models"]["aligned" if k == "C" else "full"]["gradients"])) for k in heads}
                groups.append(probe.rescore(root, [case], scorer, PROMPTS))
            metrics = probe.object02_swap_metrics.report(root, plan, *groups)["models"]
            self.assertEqual(metrics["C"]["overall"]["prompts"]["butter"]["both_win_rate"], 1.)
            self.assertEqual(metrics["aligned"]["overall"]["prompts"]["butter"]["same_site_rate"], 1.)
            self.assertEqual(scorer.score.call_count, 4)
            rows[0]["actions"][0][0] = 1.
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                probe.rescore(root, [case], scorer, PROMPTS)
