"""Exercise Object02 plan execution, pairing and resume without a GPU."""
import contextlib
import io
import unittest
from unittest.mock import patch

from eval import cf19_online as cf
from eval import object02_axes as axes
from eval import test_cf19_online as fixtures


class Object02AxesTest(unittest.TestCase):
    def setUp(self):
        case = self.case = fixtures.CF19OnlineTest()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.root = case.root / "axes"
        self.plan = dict(case.plan, preferences_dir=None, models={
            key: dict(path=key + ".npz", sha=key, epoch=epoch)
            for key, epoch in (("v3", 12), ("cf19", 30))})
        self.xy = axes.job("cf19_xy", 0)
        self.base = dict(self.xy, arm="baseline")
        self.refs = {j["arm"]: cf.verify_batch(self.batch(j), self.plan, j)
                     for j in (self.base, self.xy)}

    def batch(self, j, legacy=False):
        directory = self.case.make_batch(j)
        path = directory / "run_config.json"
        cfg = cf.read_json(path)
        cfg["server_metadata"].update(guidance="direct_" + j["axes"], guidance_axes=j["axes"])
        if legacy:
            del cfg["args"]["guidance_max_steps"]
            for file in (directory / "trajectories").glob("*.json"):
                data = cf.read_json(file)
                for field in ("initial_observation_sha256", "guided_steps", "guidance_end_reason"):
                    data["pick_guidance"].pop(field)
                cf.write_json(file, data)
        cf.write_json(path, cfg)
        return directory

    def test_legacy_requires_correct_axes_and_reset(self):
        j = axes.job("v3_xyz", 0)
        directory = self.batch(j, legacy=True)
        with self.assertRaisesRegex(ValueError, "Wrong experiment"):
            cf.verify_batch(directory, self.plan, axes.job("v3_xy", 0), legacy=True)
        rows = cf.verify_batch(directory, self.plan, j, legacy=True, motion=True)
        self.assertIsNone(rows[0]["observation"])
        self.assertEqual(rows[0]["guided_steps"], 5)
        base = self.refs["baseline"]
        axes.check_rows(rows, base, legacy=True)
        with self.assertRaisesRegex(ValueError, "observation"):
            axes.check_rows(rows, base)
        rows[0]["group"] = "wrong"
        with self.assertRaisesRegex(ValueError, "group"):
            axes.check_rows(rows, base, legacy=True)
        cmd = cf.server_args("python", "pi", self.plan, j, 8019)
        self.assertEqual(cmd[cmd.index("--axes") + 1], "xyz")
        self.assertNotIn("--preferences-dir", cmd)

    def test_resume_and_repeat_are_isolated(self):
        calls = []

        def execute(args, plan, todo, tag, stage, commit):
            for j in todo:
                calls.append(j["arm"])
                commit(j, self.batch(j))
                if len(calls) == 1:
                    raise KeyboardInterrupt

        def run(*options):
            axes.main(["--work-dir", str(self.root), "--n", "5", *options])

        with contextlib.ExitStack() as ctx:
            ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
            ctx.enter_context(patch.object(axes, "HISTORY", self.root / "absent"))
            ctx.enter_context(patch.object(axes, "make_plan", return_value=(self.plan, {}, {})))
            ctx.enter_context(patch.object(axes, "references", side_effect=lambda *a: dict(self.refs)))
            ctx.enter_context(patch.object(cf, "execute_batches", side_effect=execute))
            run("--dry-run")
            self.assertFalse(self.root.exists())
            with self.assertRaises(KeyboardInterrupt):
                run()
            run()
            run("--summary-only")
            self.assertEqual(calls, ["cf19_xyz", "v3_xy"])
            run("--rerun-old-xyz")
            run("--rerun-old-xyz", "--summary-only")
            self.assertEqual(calls, ["cf19_xyz", "v3_xy", "v3_xyz"])
        root = self.root / "reports/n05"
        self.assertFalse(cf.read_json(root / "missing/summary.json")["complete_2x2"])
        data = cf.read_json(root / "repeated/summary.json")
        self.assertTrue(data["complete_2x2"] and data["all_available_images_verified"])
        self.assertEqual(len(data["comparisons"]), 4)
        self.assertEqual(data["axes_effect_cf19_minus_v3_pp"]["following"], 0.)
        self.assertTrue((root / "repeated/paired.csv").is_file())

    def test_paired_counts(self):
        base = self.refs["baseline"]
        a = [dict(r, success=i == 1) for i, r in enumerate(base)]
        b = [dict(r, success=i in (2, 4)) for i, r in enumerate(base)]
        self.assertEqual(axes.contrast(a, b)["following"],
                         dict(delta_pp=20., gains=[2, 4], losses=[1]))

    def test_aligned_reuses_xy_and_never_runs_full(self):
        dev = self.case.plan
        probe = dict(dev, choices=[[5., 0]])
        aligned = dict(dev, models={"aligned": dict(path="aligned.npz", sha="aligned", epoch=29)},
                       training_axes="xy", guidance_axes="xyz", preferences_dir=None)
        root = self.root / "aligned"
        for source, plan, arm in ((self.case.root, dev, "baseline"), (self.root, probe, "aligned_s5_h0")):
            j = next(x for x in cf.schedule(plan, "dev", plan["choices"])
                     if x["task"] == "object02" and x["arm"] == arm and x["start"] == 0)
            directory = self.batch(dict(j, axes="xy"))
            rows = cf.verify_batch(directory, plan, j)
            batch = dict(job=j, plan=cf.digest(plan), directory=str(directory), rows=rows)
            receipt = cf._receipt(source, "dev", j)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            cf.write_json(receipt, dict(batch, digest=cf.digest(batch)))

        calls = []

        def execute(args, plan, todo, tag, stage, commit):
            self.assertEqual(todo, [axes.job("aligned_xyz", 0)])
            cmd = cf.server_args("python", "pi", plan, todo[0], 8019)
            self.assertEqual(cmd[cmd.index("--axes") + 1], "xyz")
            self.assertEqual(cmd[cmd.index("--checkpoint") + 1], "aligned.npz")
            self.assertEqual(cmd[cmd.index("--strength") + 1], "5.0")
            calls.extend(todo)
            commit(todo[0], self.batch(todo[0]))

        with contextlib.ExitStack() as ctx:
            ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
            ctx.enter_context(patch.object(axes, "SOURCE", self.case.root))
            ctx.enter_context(patch.object(axes, "PROBE", self.root))
            ctx.enter_context(patch.object(axes, "ALIGNED_DEST", root))
            ctx.enter_context(patch.object(axes, "make_aligned_plan", return_value=(aligned, dev, probe)))
            ctx.enter_context(patch.object(axes, "history", side_effect=AssertionError))
            ctx.enter_context(patch.object(cf, "execute_batches", side_effect=execute))
            options = ["--aligned", "--n", "5"]
            axes.main(options + ["--dry-run"])
            self.assertFalse(root.exists())
            axes.main(options)
            axes.main(options + ["--summary-only"])
            self.assertEqual(len(calls), 1)
            with self.assertRaisesRegex(FileNotFoundError, "Missing"):
                axes.main(["--aligned", "--n", "50", "--dry-run"])
        saved = cf.read_json(root / "reports/n05/summary.json")
        self.assertEqual(set(saved["rates"]), {"baseline", "aligned_xy", "aligned_xyz"})
        self.assertEqual(saved["plan"]["training_axes"], "xy")
        self.assertNotIn("complete_2x2", saved)
        self.assertEqual(saved["comparisons"]["aligned_xy_to_aligned_xyz"]["following"]["gains"], [])
        self.assertTrue((root / "reports/n05/paired.csv").is_file())

    def test_aligned_guard(self):
        dev = dict(self.case.plan, fingerprint="cf19")
        dev["models"]["aligned"]["epoch"] = 29
        meta = dict(epoch=29, preferences_fingerprint="cf19", encoder=dict(config_name="pi05_libero"),
                    model_config=dict(action_mode="full", state_mode="none", horizon=5),
                    training_config=dict(gradient_alignment=dict(axes="xy", weight=.1)))
        with patch.object(axes, "source_plans", return_value=(dev, {})), \
                patch.object(cf, "file_sha256", return_value="aligned") as sha, \
                patch.object(cf, "load_checkpoint", return_value=(None, None, meta)):
            plan = axes.make_aligned_plan()[0]
            self.assertEqual(set(plan["models"]), {"aligned"})
            self.assertEqual(plan["training_axes"], "xy")
            meta["training_config"]["gradient_alignment"]["axes"] = "xyz"
            with self.assertRaisesRegex(ValueError, "XY Aligned"):
                axes.make_aligned_plan()
            sha.return_value = "other"
            with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                axes.make_aligned_plan()

    def test_history_checks_control_without_imputing_images(self):
        directory = self.case.root / "historic"
        control = self.case.root / "control"
        directory.mkdir()
        control.mkdir()
        cf.write_json(control / "run_config.json", {})
        cf.write_json(directory / "paired_guidance.json",
                      {"directories": {"guided": "old/historic", "baseline": "old/control"}})
        base = self.refs["baseline"]
        prior = [dict(r, observation=None) for r in base]
        with patch.object(cf, "verify_batch", return_value=prior), contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(axes.history(directory, self.plan, base)[0]["observation"])
            prior[1]["first_xy"] = [[0, .2]] * 5
            with self.assertRaisesRegex(ValueError, "XY commands differ"):
                axes.history(directory, self.plan, base)


if __name__ == "__main__":
    unittest.main()
