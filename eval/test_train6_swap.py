"""CPU regressions for the train6 intervention. No rendering or JAX required."""

from contextlib import ExitStack, nullcontext, redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from eval import train6_swap as swap, train6_swap_replay as replay
from eval import test_layout_replay as fixture


def _goals(count):
    goals = np.zeros((2, count, 3))
    goals[0, 0, 0] = goals[1, 1, 0] = 1.
    goals[0, 1, 0] = goals[1, 0, 0] = -1.
    goals[:, 2:, 1] = 1.
    return goals


class TrainSwap(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.stack = stack
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.probe = dict(seed=7, models={k: dict(sha=k, path=k) for k in ("aligned", "C_last")},
                          tasks=swap.cf.catalog(), groups={t: {str(i): t+str(i) for i in range(4, 9)}
                                                         for t in swap.PARTNERS})
        self.response = dict(matrix=np.tile(np.eye(2), (1, 5)).tolist())
        self.plans = {t: swap.plan_task(self.probe, t, self.response, NS(starts=[0, 15, 30]))
                      for t in swap.PARTNERS}

    def test_exact_prompts_stacks_and_competitors(self):
        for t, p in self.plans.items():
            self.assertEqual(p["prompts"][0], self.probe["tasks"][t]["prompt"])
            self.assertEqual(p["exposed"][:2], [self.probe["tasks"][t]["target"], swap.PARTNERS[t]])
            self.assertNotIn("plate_1", p["exposed"])
        p = self.plans["spatial05"]
        self.assertEqual(p["groups"][1], ["cookies_1", "akita_black_bowl_1"])
        self.assertNotIn("cookies_1", p["exposed"])
        self.assertIn("black bowl on the cookie box", p["prompts"][1])

    def test_static_gradient_is_not_an_improvement_and_extra_competitor_can_win(self):
        plan = self.plans["ood11"]
        xyz = _goals(len(plan["object_ids"]))
        grad = np.repeat(xyz[:, :2, None, :2], 5, axis=2)

        def measure():
            return list(swap._measure("ood11", "aligned", 0, 4, plan, xyz, np.zeros((2, 3)), grad))[0]

        self.assertTrue(measure()["both_all"])
        grad[:, 0, :, 1] = 10.
        self.assertTrue(measure()["both_win"])
        self.assertFalse(measure()["both_all"])
        grad[0] = grad[1]
        self.assertAlmostEqual(measure()["new_gain"], 0.)
        self.assertTrue(measure()["same_site"])
        self.assertFalse(measure()["both_win"])
        grad[:] = 0
        self.assertFalse(measure()["valid"])

    def test_pair_replay_full_stack_and_late_contact(self):
        # Standard layout replay fixture with ten settling actions.
        class Env(fixture.Env):
            def reset(self):
                super().reset()
                self.t = -10

            def evaluate_conditions(self, names):
                return {k: False for k in names}

        spec = dict(task_key="key", spec={"conditions": ["condition"]}, scene="scene")
        traj = dict(episode_index=0, pick_guidance=dict(arm="baseline", status="valid",
                    init_state_id=0, split_group_id="group", initial_observation_sha256="obs"),
                    steps=[dict(timestep=i+10, action=[i / 20.] * 7, eef_pos=fixture._eef(i+1)) for i in range(10)])
        main = NS(LIBERO_DUMMY_ACTION=[0.] * 7, LIBERO_ENV_RESOLUTION=8)
        self.stack.enter_context(patch.object(replay, "OnlineEpisode", return_value=NS(
            group="group", initial_observation_sha256="obs", begin=lambda *_: None)))
        self.stack.enter_context(patch.object(replay.layout, "_reader", side_effect=lambda e, _: fixture._reader(e, fixture.CONFIG)))
        for fault in (None, "robot", "stack"):
            env = Env(fault)
            scene = NS(sim=env, task_key="key", states=[fixture.INITIAL], seed=7, main=main)
            rows = replay.capture(scene, spec, traj, [0, 5], ["bowl", "can", "box", "plate"], 1e-5,
                                  groups=fixture.GROUPS, layout_atol=.003, min_pixels=16)
            self.assertEqual(rows[0]["image"].shape, (2, 8, 8, 3))
            first, second = rows[0]["goals"]
            np.testing.assert_allclose(first[0]-first[2], second[0]-second[2])
            np.testing.assert_allclose(first[1, :2], second[0, :2])
            if fault:
                self.assertTrue(rows[1]["skip_reason"].startswith("swap_"))
            else:
                self.assertEqual(env.actions[:20], env.actions[20:])
                np.testing.assert_array_equal(*rows[1]["actions"])
                np.testing.assert_array_equal(*rows[1]["endpoint"])

    def test_unseen_init_offsets_resume_skip_and_preserve_reports(self):
        for sub in ("params", "assets"):
            (self.root / sub).mkdir()

        def episodes(_, probe, task, arm, n):
            self.assertEqual(arm, "baseline")
            return {i: dict(pick_guidance=dict(split_group_id=task+str(i), queries=[dict(step=t) for t in (0, 15, 30)],
                                               stop_step=31), steps=[dict(action=[0.] * 7)] * 35)
                    for i in range(4, 4+n)}

        def capture(scene, spec, traj, starts, ids, atol, **kwargs):
            frame = dict(image=np.arange(2)[:, None], wrist_image=np.arange(2)[:, None], state=np.zeros((2, 8)),
                         actions=np.zeros((2, 5, 7)), goals=_goals(len(ids)), start_eef=np.zeros((2, 3)),
                         endpoint=np.zeros((2, 3)))
            return [frame, dict(skip_reason="swap_unstable_layout")]

        def infer(window, prompts):
            self.assertEqual(len(prompts), 2)
            self.assertEqual(set(window), set(swap.fixed.INPUTS))
            return {m: dict(gradients=np.repeat(_goals(3)[window["image"][0], :2, None, :2], 5, axis=1))
                    for m in self.probe["models"]}

        def run(stage, n, *args):
            swap.main([stage, "--work-dir", str(self.root), "--pi", str(self.root), "--n", str(n), *args])

        self.stack.enter_context(redirect_stdout(io.StringIO()))
        for k, v in (("load_plan", self.probe), ("response", self.response)):
            self.stack.enter_context(patch.object(swap.source, k, return_value=v))
        self.stack.enter_context(patch.object(swap.source, "episodes", side_effect=episodes))
        self.stack.enter_context(patch.object(swap.fixed, "_check_scene"))
        self.stack.enter_context(patch.object(swap.fixed, "_check_controller"))
        self.stack.enter_context(patch("eval.collect_pick_data._check_linux_host"))
        self.stack.enter_context(patch("eval.object02_fixed_replay.open_scene", side_effect=lambda *_: nullcontext(1)))
        cap = self.stack.enter_context(patch.object(replay, "capture", side_effect=capture))
        head = self.stack.enter_context(patch.object(swap.fixed, "FixedPromptGradients"))
        head.return_value.checkpoint_sha256 = {k: k for k in self.probe["models"]}
        head.return_value.score_prompts.side_effect = infer
        root = self.root / swap.DEST
        run("check", 1)
        self.assertFalse(root.exists())
        for n in (1, 2, 2):
            run("prepare", n)
            run("score", n)
        self.assertEqual(cap.call_count, 6)
        self.assertEqual(head.call_count, 2)
        self.assertEqual(head.return_value.score_prompts.call_count, 12)
        run("summary", 2, "--tasks", "spatial05")
        self.assertTrue((root / "reports/n02_spatial05/windows.csv").is_file())
        result = swap.cf.read_json(root / "reports/n02/summary.json")
        self.assertEqual((result["paired"], result["requested"]), (6, 18))
        self.assertEqual(result["skips"], {"swap_unstable_layout": 6, "at_or_after_first_close": 6})
        self.assertEqual(result["tasks"]["spatial02"]["models"]["aligned"]["requested"]["both_all_rate"], 1.)
        (root / "ood11/frames/i004.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Cached frame"):
            run("score", 2)


if __name__ == "__main__":
    unittest.main()
