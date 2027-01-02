"""Development-only S5 scheduling and paired Following checks, without a GPU."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval import cf19_online as cf
from eval import cf19_s5_probe as probe
from eval import cf19_layout_online as layout


class StrengthFiveProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for field, folder in (("SOURCE", "old"), ("DEST", "new")):
            change = patch.object(probe, field, Path(tmp.name) / folder)
            change.start()
            self.addCleanup(change.stop)
        plan = dict(schema=cf.PROCEDURE, seed=7, batch_size=5, tasks=cf.catalog(),
                    choices=[[1., 0], [1., 30], [3., 0], [3., 30]])
        summary = dict(overall={cf.arm_name(m, s, h): dict(pick=.2, success=.1, no_pick=0.)
                               for m in cf.MODELS for s, h in plan["choices"]})
        (probe.SOURCE / "dev").mkdir(parents=True)
        cf.write_json(probe.SOURCE / "plan.json", plan)
        cf.write_json(probe.SOURCE / "dev/summary.json", summary)
        cf.write_json(probe.SOURCE / "selection.json", cf.selection(plan, summary))
        for j in cf.schedule(plan, "dev", plan["choices"]):
            if j["start"] < 10 and j["arm"] in ("baseline", "full_s3_h0", "aligned_s3_h0"):
                self.save(probe.SOURCE, plan, j)

    def save(self, root, plan, job):
        t = job["task"]
        rows = [dict(task=t, arm=job["arm"], init=i, group=str(i), status="valid",
                     observation="hash", key=i, scene=plan["tasks"][t]["scene"],
                     prompt=t, target=t, pick="correct", success=job["arm"] in ("aligned_s5_h0", "C_last_s3_h0"),
                     touch=True, first_xy=[[0., 0.]] * 5, guided_steps=0)
                for i in range(job["start"], job["start"] + job["count"])]
        batch = dict(job=job, plan=cf.digest(plan), rows=rows, directory="fixture")
        path = cf._receipt(root, "dev", job)
        path.parent.mkdir(parents=True, exist_ok=True)
        cf.write_json(path, dict(batch, digest=cf.digest(batch)))

    def test_dry_run_and_resume(self):
        with patch.object(probe, "run_jobs") as run, redirect_stdout(io.StringIO()) as output:
            probe.main(["--dry-run"])
            self.assertIn("reused baseline/s3: 75 | new s5 episodes: 50", output.getvalue())
            self.assertFalse(probe.DEST.exists())
            plan, jobs, _ = probe.load_prior(5)
            self.assertEqual(len(jobs), 10)
            self.assertEqual({j["arm"] for j in jobs}, {"full_s5_h0", "aligned_s5_h0"})
            for j in jobs:
                self.assertEqual(plan["tasks"][j["task"]]["role"], "online_dev")
                self.save(probe.DEST, plan, j)
            probe.main(["--n", "10", "--dry-run"])
            self.assertIn("reused baseline/s3: 150 | new s5 episodes: 50", output.getvalue())
            run.assert_not_called()

    def test_following_and_selection_integrity(self):
        plan, jobs, rows = probe.load_prior(5)
        for j in jobs:
            self.save(probe.DEST, plan, j)
            rows.extend(cf.read_batch(probe.DEST, "dev", plan, j))
        with redirect_stdout(io.StringIO()) as output:
            probe.report(rows, 5)
        self.assertIn("aligned_s3_h0 -> aligned_s5_h0  Following gains=25 losses=0", output.getvalue())
        rows[-1]["observation"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            probe.report(rows, 5)
        cf.write_json(probe.SOURCE / "selection.json", {})
        with self.assertRaisesRegex(ValueError, "selection"):
            probe.load_prior(5)

    def test_layout_s5_only_last_reuses_s3_and_resumes(self):
        args = ["--work-dir", str(probe.DEST), "--policy-python", "py", "--pi", "pi", "--strength", "5"]
        src = cf.read_json(probe.SOURCE/"plan.json")
        summary = cf.read_json(probe.SOURCE/"dev/summary.json")
        summary["overall"]["aligned_s3_h0"]["pick"] = .5
        cf.write_json(probe.SOURCE/"dev/summary.json", summary)
        cf.write_json(probe.SOURCE/"selection.json", cf.selection(src, summary))
        models = {"C_last": dict(epoch=16, path="C/last.npz", sha="last")}
        old, dest = (probe.DEST / f"online_s{s}_h0_seed7" for s in (3, 5))
        with patch.object(layout, "check_models", return_value=models), patch.object(probe, "run_jobs") as run, \
                redirect_stdout(io.StringIO()) as output:
            s3, controls, _ = layout.prepare(probe.DEST, 10, "last")
            old.mkdir(parents=True)
            cf.write_json(old/"probe.json", s3)
            for j in controls:
                self.save(old, s3, j)
            layout.main(args + ["--dry-run"])
            self.assertIn("new episodes: 25", output.getvalue())
            self.assertFalse(dest.exists())
            plan, jobs, base = layout.prepare_last_s5(probe.DEST, 5)
            self.assertEqual(len(base), 75)
            self.assertEqual({r["arm"] for r in base}, set(layout.REFS + ("C_last_s3_h0",)))
            self.assertEqual(len(jobs), 5)
            self.assertEqual({j["task"] for j in jobs}, {j["task"] for j in controls})
            for job in jobs:
                self.assertEqual((job["model"], job["strength"], job["cap"], job["arm"]),
                                 ("C_last", 5., 0, "C_last_s5_h0"))
                self.assertIn("C/last.npz", cf.server_args("py", "pi", dict(plan, preferences_dir=None), job, 8019))
                self.save(dest, plan, job)
            cf.write_json(dest/"probe.json", plan)
            with patch.object(cf, "verify_batch", side_effect=lambda _, p, j, **kw: cf.read_batch(dest, "dev", p, j)):
                layout.main(args + ["--summary-only"])
            result = cf.read_json(dest/"reports/n05/following.json")
            self.assertEqual(result["paired"]["C_last_s3_h0_to_C_last_s5_h0"]["losses"], 25)
            layout.main(args + ["--n", "10", "--dry-run"])
            self.assertIn("reused controls: 150 | new episodes: 25", output.getvalue())
            self.assertEqual(cf.read_json(old/"probe.json"), s3)
            cf.write_json(old/"probe.json", dict(s3, seed=8))
            with self.assertRaisesRegex(ValueError, "S3 plan"):
                layout.main(args + ["--dry-run"])
            run.assert_not_called()

    def test_layout_s3_development_only_and_incremental_reports(self):
        args = ["--work-dir", str(probe.DEST), "--policy-python", "py", "--pi", "pi"]
        with self.assertRaisesRegex(ValueError, "S3"):
            layout.main(args + ["--dry-run"])
        src = cf.read_json(probe.SOURCE/"plan.json")
        summary = cf.read_json(probe.SOURCE/"dev/summary.json")
        summary["overall"]["aligned_s3_h0"]["pick"] = .5
        cf.write_json(probe.SOURCE/"dev/summary.json", summary)
        cf.write_json(probe.SOURCE/"selection.json", cf.selection(src, summary))
        models = {k: dict(epoch=i) for k, i in zip(("aligned", "C_best", "C_last"), (29, 8, 16))}
        dest = probe.DEST / "online_s3_h0_seed7"
        with patch.object(layout, "check_models", return_value=models), patch.object(probe, "run_jobs") as run, \
                redirect_stdout(io.StringIO()) as output:
            layout.main(args + ["--dry-run"])
            self.assertIn("new episodes: 50", output.getvalue())
            self.assertFalse(dest.exists())
            plan, jobs, base = layout.prepare(probe.DEST, 5, None)
            self.assertEqual({r["arm"] for r in base}, set(layout.REFS))
            self.assertEqual([j["model"] for j in jobs], ["C_best"] * 5 + ["C_last"] * 5)
            self.assertTrue(all((j["strength"], j["cap"], plan["tasks"][j["task"]]["role"])
                                == (3., 0, "online_dev") for j in jobs))
            dest.mkdir(parents=True)
            cf.write_json(dest/"probe.json", plan)
            for j in jobs:
                self.save(dest, plan, j)
            layout.main(args + ["--n", "10", "--only", "last", "--dry-run"])
            self.assertIn("new episodes: 25", output.getvalue())
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                layout.main(args + ["--summary-only", "--n", "10"])
            with patch.object(cf, "verify_batch", side_effect=lambda _, p, j, **kw: cf.read_batch(dest, "dev", p, j)):
                layout.main(args + ["--summary-only"])
            result = cf.read_json(dest/"reports/n05/following.json")
            self.assertEqual(result["paired"]["C_best_s3_h0_to_C_last_s3_h0"]["net"], 25)
            self.assertEqual(result["task_mean_except_spatial10"]["C_last_s3_h0"], 1.)
            cf.write_json(dest/"probe.json", dict(plan, seed=123))
            with self.assertRaisesRegex(ValueError, "mix"):
                layout.main(args + ["--dry-run"])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
