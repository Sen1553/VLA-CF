"""Exercise four-arm attribution on paired synthetic Object02 frames."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from eval import cf19_layout_probe as probe
from eval.test_object02_swap_metrics import _case
from eval.object02_gradients import IDS, PROMPTS


class AblationProbeTest(unittest.TestCase):
    def test_shared_config_required(self):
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
        plan = dict(jacobian_sha="J", calibration="train")
        probe.verify_heads(records, plan)
        records["C"]["training_config"]["gradient_alignment"]["distractor_rho"] = .3
        with self.assertRaisesRegex(ValueError, "hyperparameters"):
            probe.verify_heads(records, plan)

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
