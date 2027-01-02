"""CPU tests for paired S7 development runs, control provenance and recovery."""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval import cf19_dev_s7 as s7, cf19_online as cf


class DevelopmentS7Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = self.root / "original"
        self.old = self.root / "online_s3_h0_seed7"
        self.dest = self.root / "online_s7_h0_seed7"
        (source / "dev").mkdir(parents=True)
        self.old.mkdir()
        (self.root / "params").mkdir()
        self.args = ["--work-dir", str(self.root), "--pi", str(self.root), "--policy-python", __file__]
        models = {k: dict(epoch=i, path=k + ".npz", sha=k) for k, i in
                  (("aligned", 29), ("C_last", 16), ("C_best", 8))}
        for change in (patch.object(s7.prior, "SOURCE", source),
                       patch.object(s7.layout, "check_models", return_value=models),
                       patch.object(cf, "preference_fingerprint", return_value="fp")):
            change.start()
            self.addCleanup(change.stop)
        plan = dict(schema=cf.PROCEDURE, tasks=cf.catalog(), seed=7, batch_size=5,
                    preferences_dir="prefs", fingerprint="fp", choices=[[1., 0], [3., 0]])
        result = dict(overall={cf.arm_name(m, s, h): dict(pick=s/10, success=0., no_pick=0.)
                               for m in cf.MODELS for s, h in plan["choices"]})
        cf.write_json(source / "plan.json", plan)
        cf.write_json(source / "dev/summary.json", result)
        cf.write_json(source / "selection.json", cf.selection(plan, result))
        for job in cf.schedule(plan, "dev", plan["choices"]):
            if job["arm"] in s7.layout.REFS and job["start"] < 10:
                self.save(source, plan, job)
        s3, controls, _ = s7.layout.prepare(self.root, 10, "last")
        cf.write_json(self.old / "probe.json", s3)
        for job in controls:
            self.save(self.old, s3, job)

    @staticmethod
    def rows(path, plan, job, **kwargs):
        task = job["task"]
        spec = plan["tasks"][task]
        return [dict(arm=job["arm"], task=task, init=i, scene=spec["scene"], group=str(i),
                     prompt=spec["prompt"], target=spec["target"], observation="obs", key=i,
                     status="valid", pick="correct", success=job["arm"] == "aligned_s7_h0",
                     touch=True, first_xy=[[0., 0.]] * 5, guided_steps=0)
                for i in range(job["start"], job["start"] + job["count"])]

    def save(self, root, plan, job):
        path = cf._receipt(root, "dev", job)
        path.parent.mkdir(parents=True, exist_ok=True)
        batch = dict(job=job, plan=cf.digest(plan), rows=self.rows(None, plan, job), directory="fixture")
        cf.write_json(path, dict(batch, digest=cf.digest(batch)))

    def test_only_s7_dev_and_unchanged_controls(self):
        original = (self.old / "probe.json").read_bytes()
        with redirect_stdout(io.StringIO()) as out, patch.object(cf, "execute_batches") as run:
            s7.main(self.args + ["--dry-run"])
            self.assertIn("Reused controls: 150", out.getvalue())
            self.assertIn("pending batches: 20 | new episodes: 100", out.getvalue())
            self.assertFalse(self.dest.exists())
            with self.assertRaisesRegex(ValueError, "Missing S7"):
                s7.main(self.args + ["--summary-only"])
            run.assert_not_called()
        plan, jobs, controls = s7.prepare(self.root, 10)
        self.assertEqual(set(plan["models"]), {"aligned", "C_last"})
        self.assertEqual(set(r["arm"] for r in controls), set(s7.REFS))
        self.assertEqual({j["task"] for j in jobs}, set(s7.TASKS))
        self.assertEqual([j["model"] for j in jobs], ["aligned"] * 10 + ["C_last"] * 10)
        for job in jobs:
            self.assertEqual((job["strength"], job["cap"], plan["tasks"][job["task"]]["role"]),
                             (7., 0, "online_dev"))
        self.assertEqual(original, (self.old / "probe.json").read_bytes())
        cf.write_json(self.old / "probe.json", {})
        with self.assertRaisesRegex(ValueError, "S3 plan"):
            s7.prepare(self.root, 10)

    def test_resumes_and_verifies_before_reporting(self):
        def execute(args, plan, jobs, tag, stage, commit):
            self.assertEqual(stage, "dev")
            for job in jobs:
                commit(job, Path("fixture"))
        with redirect_stdout(io.StringIO()), patch.object(cf, "verify_batch", side_effect=self.rows), \
                patch.object(cf, "execute_batches", side_effect=execute) as run:
            s7.main(self.args + ["--n", "5"])
            s7.main(self.args)
            s7.main(self.args + ["--summary-only"])
            self.assertEqual(run.call_count, 2)
            self.assertEqual([j["start"] for j in run.call_args[0][2]], [5] * 10)
            result = cf.read_json(self.dest / "reports/n10/following.json")
            self.assertEqual(result["paired"]["aligned_s3_h0_to_aligned_s7_h0"]["net"], 50)
            self.assertEqual(result["task_mean_except_spatial10"]["C_last_s7_h0"], 0.)
            self.assertTrue((self.dest / "reports/n05/summary.json").is_file())
            with patch.object(cf, "verify_batch", return_value=[]), self.assertRaisesRegex(ValueError, "differs"):
                s7.main(self.args + ["--summary-only"])

    def test_wrong_noise_is_never_committed(self):
        plan, jobs, controls = s7.prepare(self.root, 5)
        job = jobs[0]
        rows = self.rows(None, plan, job)
        rows[-1]["key"] += 9
        with patch.object(cf, "verify_batch", return_value=rows), self.assertRaisesRegex(ValueError, "Unpaired"):
            s7.verified(self.dest, plan, job, controls, Path("fixture"))
        self.assertFalse(cf._receipt(self.dest, "dev", job).exists())


if __name__ == "__main__":
    unittest.main()
