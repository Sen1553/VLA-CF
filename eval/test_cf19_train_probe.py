"""Train-reset selection, paired metrics and recovery without starting a policy."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval import cf19_train_probe as probe
from eval import cf19_online as cf


class TrainProbeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tasks = cf.catalog()
        self.episodes = []
        for t, start in probe.STARTS.items():
            spec = self.tasks[t]
            for i in range(start, start + 5):
                self.episodes.append(dict(task_key=spec["task_key"], init_state_id=i, split="train",
                                          split_group_id=spec["scene"] + "/" + str(i), paired_windows=1))
        self.groups = probe.training_groups(self.tasks, self.episodes)

    def test_selection_rejects_wrong_split_repeats_and_no_pairs(self):
        for bad in (dict(split="validation"), dict(paired_windows=0), dict(init_state_id=5)):
            with self.assertRaises(ValueError):
                probe.training_groups(self.tasks, [dict(self.episodes[0], **bad)] + self.episodes[1:])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            probe.training_groups(self.tasks, self.episodes + [dict(self.episodes[0], split="test")])
        with self.assertRaisesRegex(ValueError, "shared"):
            self.episodes[-1]["split_group_id"] += "different"
            probe.training_groups(self.tasks, self.episodes)

    def batch(self, directory, plan, job, *, motion=False):
        task = job["task"]
        spec = self.tasks[task]
        return [dict(task=task, arm=job["arm"], init=int(i), group=g, observation=g, key=int(i),
                     scene=spec["scene"], prompt=spec["prompt"], target=spec["target"], status="valid",
                     pick="correct", success=True, touch=True, guided_steps=0, picked=spec["target"],
                     first_xy=[[0., 0.]] * 5, directory=str(directory))
                for i, g in self.groups[task].items()]

    def test_switches_count_shared_picks_and_exclude_bad_observation(self):
        rows = [r for j in probe.schedule(False) for r in self.batch("", {}, j) if r["arm"] == "baseline"]
        lookup = {(r["task"], r["init"]): r for r in rows}
        lookup["spatial01", 12].update(observation="different")
        lookup["spatial01", 13].update(pick="wrong", picked=lookup["spatial02", 13]["picked"])
        for task in ("spatial01", "spatial02"):
            lookup[task, 14].update(picked=None, pick="no_pick")
        with contextlib.redirect_stdout(io.StringIO()):
            summary = probe.switches(rows)["spatial01_spatial02"]
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["arms"]["baseline"],
                         dict(both_correct=2, rate=.5, both_picked=3, same_object=1))

    def test_dry_pilot_resume_and_summary(self):
        folder = self.root / "online_s3_h0_seed7"
        folder.mkdir()
        prefs = self.root / "prefs"
        prefs.mkdir()
        (prefs / "episodes.jsonl").write_text("\n".join(map(json.dumps, self.episodes)), encoding="utf-8")
        for name in ("manifest.json", "windows.jsonl", "pairs.jsonl", "matches.jsonl"):
            (prefs / name).write_text("{}", encoding="utf-8")
        models = {}
        for m in ("aligned", "C_last"):
            path = self.root / (m + ".npz")
            path.write_text(m)
            models[m] = dict(path=str(path), epoch=16, sha=cf.file_sha256(path))
        cf.write_json(folder / "probe.json", dict(schema=cf.PROCEDURE, purpose="dev_layout_c_s3_v1",
                      tasks=self.tasks, models=models, seed=7, choices=[[3., 0]], preferences_dir=str(prefs),
                      fingerprint=cf.preference_fingerprint(prefs)))
        completed = []

        def execute(args, plan, jobs, tag, stage, commit):
            self.assertEqual(stage, "train")
            for job in jobs:
                commit(job, self.root / job["arm"])
                completed.append(job)

        cmd = ["--work-dir", str(self.root), "--pi", "unused", "--policy-python", "unused"]
        out = self.root / "train6_s3_h0_seed7"
        with patch.object(cf, "execute_batches", execute), patch.object(cf, "verify_batch", self.batch), \
                contextlib.redirect_stdout(io.StringIO()):
            probe.main(cmd + ["--dry-run"])
            self.assertFalse(out.exists())
            probe.main(cmd + ["--pilot"])
            self.assertEqual(len(completed), 3)
            with self.assertRaisesRegex(ValueError, "Missing"):
                probe.main(cmd + ["--summary-only"])
            probe.main(cmd)
            probe.main(cmd + ["--summary-only"])
            self.assertEqual(len(completed), 18)
            self.assertEqual(sum(j["count"] for j in completed), 90)
            self.assertEqual(set(j["task"] for j in completed), set(probe.STARTS))
            result = cf.read_json(out / "reports/n05/summary.json")
            self.assertEqual(result["requested"], 30)
            self.assertEqual(result["instruction_swaps"]["spatial05_spatial13"]["n"], 5)
            (self.root / "C_last.npz").write_text("other")
            with self.assertRaisesRegex(ValueError, "C_last"):
                probe.main(cmd)


if __name__ == "__main__":
    unittest.main()
