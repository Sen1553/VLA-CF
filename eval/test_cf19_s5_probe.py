"""Development-only S5 scheduling and paired Following checks, without a GPU."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval import cf19_online as cf
from eval import cf19_s5_probe as probe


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
                     prompt=t, target=t, pick="correct", success=job["arm"] == "aligned_s5_h0",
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


if __name__ == "__main__":
    unittest.main()
