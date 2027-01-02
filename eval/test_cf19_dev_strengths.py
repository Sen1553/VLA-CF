"""Seven-arm development checks using only saved batch receipts."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval import cf19_dev_strengths as sweep, cf19_online as cf
from eval import cf19_s5_probe as prior, cf19_layout_online as layout


class DevSweepTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = ["--work-dir", temp.name, "--n", "10"]
        self.out = self.root / "online_strengths_xy_v1/reports/n10"
        models = {k: dict(epoch=i, path=k + ".npz", sha=k) for k, i in
                  (("aligned", 29), ("C_last", 16), ("C_best", 8))}
        for change in (patch.object(prior, "SOURCE", self.root / "old"),
                       patch.object(prior, "DEST", self.root / "probe"),
                       patch.object(layout, "check_models", return_value=models)):
            change.start()
            self.addCleanup(change.stop)
        source = dict(schema=cf.PROCEDURE, tasks=cf.catalog(), seed=7, batch_size=5,
                      preferences_dir="prefs", fingerprint="fp", models={"aligned": models["aligned"]},
                      choices=[[1., 0], [3., 0]])
        result = dict(overall={cf.arm_name(m, s, h): dict(pick=s/10, success=0., no_pick=0.)
                               for m in cf.MODELS for s, h in source["choices"]})
        (prior.SOURCE / "dev").mkdir(parents=True)
        cf.write_json(prior.SOURCE / "plan.json", source)
        cf.write_json(prior.SOURCE / "dev/summary.json", result)
        cf.write_json(prior.SOURCE / "selection.json", cf.selection(source, result))
        for j in cf.schedule(source, "dev", source["choices"]):
            if j["arm"] in ("baseline", "full_s3_h0", "aligned_s3_h0") and j["start"] < 10:
                self.save(prior.SOURCE, source, j)
        s3, jobs, _ = layout.prepare(self.root, 10, "last")
        self.record(self.root / "online_s3_h0_seed7", s3, jobs)
        old, jobs, _ = prior.load_prior(10)
        self.record(prior.DEST, old, [j for j in jobs if j["arm"] == "aligned_s5_h0"])
        self.old, self.old_job = old, next(j for j in jobs if j["arm"] == "aligned_s5_h0")
        self.s5, self.jobs5, _ = layout.prepare_last_s5(self.root, 10)
        self.last = self.root / "online_s5_h0_seed7"
        self.record(self.last, self.s5, [j for j in self.jobs5 if not j["start"]])

    def record(self, dest, plan, jobs):
        dest.mkdir(exist_ok=True)
        cf.write_json(dest / "probe.json", plan)
        for job in jobs:
            self.save(dest, plan, job)

    @staticmethod
    def save(dest, plan, job, offset=0):
        task, arm = job["task"], job["arm"]
        rows = [dict(arm=arm, task=task, init=i, scene=plan["tasks"][task]["scene"], group=str(i),
                     prompt=task, target=task, observation="obs", key=i + offset, status="valid",
                     pick="correct", success=arm == "aligned_s7_h0" or task == "spatial10",
                     touch=True, guided_steps=0, first_xy=[[0., 0.]] * 5)
                for i in range(job["start"], job["start"] + job["count"])]
        batch = dict(job=job, plan=cf.digest(plan), directory="archived", rows=rows)
        path = cf._receipt(dest, "dev", job)
        path.parent.mkdir(parents=True, exist_ok=True)
        cf.write_json(path, dict(batch, digest=cf.digest(batch)))

    def test_partial_budget_and_paired_report(self):
        lock = (prior.SOURCE / "selection.json").read_bytes()
        with redirect_stdout(StringIO()) as out, patch.object(cf, "verify_batch") as verify:
            sweep.main(self.args + ["--dry-run"])
            self.assertIn("pending batches: 25 | new episodes: 125", out.getvalue())
            self.assertIn("C_last_s5_h0 new episodes: 25", out.getvalue())
            with self.assertRaisesRegex(ValueError, "layout_s5"):
                sweep.main(self.args)
            self.assertFalse(self.out.exists())
            self.record(self.last, self.s5, self.jobs5)
            s7, jobs, _ = sweep.s7.prepare(self.root, 10)
            self.record(self.root / "online_s7_h0_seed7", s7, jobs)
            sweep.main(self.args)
            verify.assert_not_called()
        self.assertEqual(lock, (prior.SOURCE / "selection.json").read_bytes())
        summary = cf.read_json(self.out / "summary.json")
        self.assertEqual(set(summary["overall"]), set(sweep.ORDER))
        self.assertEqual(summary["requested"], 50)
        changes = cf.read_json(self.out / "following.json")
        self.assertEqual(changes["paired"]["aligned_s5_h0_to_aligned_s7_h0"]["net"], 40)
        self.assertEqual(changes["paired"]["aligned_s7_h0_to_C_last_s7_h0"]["net"], -40)
        self.assertEqual(changes["task_mean_except_spatial10"]["C_last_s5_h0"], 0.)

    def test_missing_archived_batch_has_recovery_hint(self):
        cf._receipt(prior.DEST, "dev", self.old_job).unlink()
        with self.assertRaisesRegex(ValueError, "s5_probe --n 10 --dry-run"):
            sweep.main(self.args + ["--dry-run"])

    def test_noise_mismatch_rejected_during_preflight(self):
        self.save(prior.DEST, self.old, self.old_job, offset=1)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            sweep.main(self.args + ["--dry-run"])


if __name__ == "__main__":
    unittest.main()
