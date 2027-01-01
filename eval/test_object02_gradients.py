"""Tests for fixed-input diagnostics without GPU weights or rendering."""

from contextlib import nullcontext, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval import object02_gradients as g
from eval import object02_gradient_metrics as metrics
from pick_scorer.build_gradient_labels import _direction


J = np.tile(np.eye(2), (1, 5))
GOALS = np.array([[1, 0, 9], [0, 1, 4], [-1, 0, 2]], float)
GRAD = np.repeat(GOALS[:, None, :2], 5, axis=1)


def measure(gradients, goals=GOALS):
    model = dict(scores=[3, 2, 1], gradients=gradients)
    return metrics.measure(J, dict(init=0, step=0, goals=goals, endpoint=[0, 0, 1], models={"m": model}), "m")


def episode(init=0):
    return dict(pick_guidance=dict(queries=[{"step": t} for t in (0, 15, 30)], stop_step=34,
                                   split_group_id=f"group{init}"),
                steps=[dict(action=[0.] * 7) for _ in range(40)])


class DiagnosticsTest(unittest.TestCase):
    def test_correct_directions(self):
        prompts, swaps = measure(GRAD)
        self.assertTrue(all(r["own_win"] for r in prompts))
        self.assertTrue(all(r["both_win"] for r in swaps))
        self.assertAlmostEqual(prompts[0]["cos_tomato_sauce"], -1.)
        self.assertAlmostEqual(swaps[0]["grad_cos"], 0.)

    def test_matches_training_on_nonuniform_matrix(self):
        rng = np.random.default_rng(1)
        matrix = rng.normal(size=(2, 10))
        endpoint = np.asarray([0.1, -0.4, 3.])
        grad = [_direction(matrix, goal, endpoint, 0)[0] for goal in GOALS]
        row = dict(init=0, step=15, goals=GOALS, endpoint=endpoint,
                   models={"m": dict(scores=[0]*3, gradients=grad)})
        prompts, _ = metrics.measure(matrix, row, "m")
        np.testing.assert_allclose([p["own_cos"] for p in prompts], 1.)

    def test_common_bias_ties_and_zero(self):
        prompts, swaps = measure(np.repeat(GRAD[1:2], 3, axis=0))
        self.assertEqual([r["winner"] for r in prompts], ["cream_cheese"] * 3)
        self.assertFalse(any(r["both_win"] for r in swaps))
        self.assertAlmostEqual(swaps[1]["grad_cos"], 1.)
        self.assertAlmostEqual(swaps[1]["reference_cos"], -1.)
        goals = GOALS.copy()
        goals[1] = goals[0]
        prompts, swaps = measure(GRAD, goals)
        self.assertEqual(prompts[0]["winner"], "tie")
        self.assertFalse(swaps[0]["both_win"])
        prompts, swaps = measure(np.zeros_like(GRAD))
        self.assertIsNone(prompts[0]["own_cos"])
        self.assertFalse(prompts[0]["own_win"])
        self.assertIsNone(swaps[0]["grad_cos"])
        self.assertFalse(swaps[0]["both_win"])

    def test_exact_query_boundary(self):
        traj = episode()
        traj["steps"][0]["action"][0] = 1.01
        starts, skipped = g.select_windows(traj, [0, 15, 30])
        self.assertEqual(starts, [15])
        self.assertEqual([r["reason"] for r in skipped], ["xyz_out_of_range", "at_or_after_first_close"])
        traj["pick_guidance"]["stop_step"] = 35
        self.assertEqual(g.select_windows(traj, [30])[0], [30])
        with self.assertRaisesRegex(ValueError, "Missing"):
            g.select_windows(traj, [10])

    def test_check_prepare_resume_score_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp) / "diag"
            for folder in ("params", "assets"):
                (Path(tmp) / folder).mkdir()
            plan = dict(schema=g.SCHEMA, object_ids=g.IDS, prompts=g.PROMPTS, models={"full": {"sha": "a"},
                        "aligned": {"sha": "b"}}, task={}, seed=7, starts=[0, 15, 30], atol=1e-5, matrix=J.tolist())
            frame = dict(image=np.zeros((2, 2, 3)), wrist_image=np.zeros((2, 2, 3)), state=np.zeros(8),
                         actions=np.zeros((5, 7)), goals=GOALS, start_eef=np.zeros(3), endpoint=np.zeros(3))
            def run(stage, n):
                g.main([stage, "--work-dir", str(root), "--pi", tmp, "--n", str(n)])
            def analyze(data, prompts):
                self.assertEqual(set(data), set(g.INPUTS))
                self.assertEqual(prompts, g.PROMPTS)
                return {k: dict(scores=np.arange(3), gradients=GRAD) for k in plan["models"]}
            with patch.object(g, "source_plan", return_value=({}, plan)), \
                    patch.object(g, "_check_scene"), patch.object(g, "_check_controller"), \
                    patch.object(g, "baseline", side_effect=lambda _, n: [(i, episode(i)) for i in range(n)]), \
                    patch("eval.collect_pick_data._check_linux_host"), \
                    patch("eval.object02_fixed_replay.open_scene", side_effect=lambda *a: nullcontext(1)), \
                    patch("eval.object02_fixed_replay.capture", return_value=[frame, frame]) as cap, \
                    patch.object(g, "FixedPromptGradients") as adapter:
                adapter.return_value.checkpoint_sha256 = {"full": "a", "aligned": "b"}
                adapter.return_value.score.side_effect = analyze
                run("check", 2)
                self.assertFalse(root.exists())
                for n in (1, 2, 2):
                    run("prepare", n)
                    run("score", n)
                self.assertEqual(cap.call_count, 2)
                self.assertEqual(adapter.call_count, 2)
                self.assertEqual(adapter.return_value.score.call_count, 4)
                run("summary", 2)
                out = g.read_json(root / "reports/n02/summary.json")
                self.assertEqual(out["windows"], 4)
                self.assertEqual(len(out["skipped"]), 2)
                self.assertEqual(out["models"]["aligned"]["by_step"]["30"]["windows"], 0)
                self.assertTrue((root / "reports/n01/per_prompt.csv").is_file())
                self.assertTrue((root / "reports/n02/swaps.csv").is_file())
                (root / "frames/i000.npz").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Cached frame"):
                    run("prepare", 2)


if __name__ == "__main__":
    unittest.main()
