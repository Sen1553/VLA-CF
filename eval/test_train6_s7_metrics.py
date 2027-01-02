"""CPU checks for per-episode aggregation and complete S7 query coverage."""

from contextlib import redirect_stdout
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from eval import train6_s7_metrics as phase
from pick_scorer.common import read_json


PLAN = dict(strength=7, starts=None)


def episode(init, count, cosine, model="aligned"):
    ident = dict(task="spatial05", arm=model + "_s7_h0", init=init, target="ramekin")
    rows = []
    for step in range(0, count, 5):
        prefix = min(count-step, 5)
        row = dict(ident, model=model, step=step, last_query=step+prefix == count,
                   logged_steps=prefix, common_steps=prefix, max_action_error=0.,
                   oracle_grad_cos=cosine, oracle_flow_cos=cosine, delta_xy_l2=1.)
        row.update({key: cosine if prefix == 5 else None for key in phase.FULL_FIELDS})
        row["grad_delta_cos"] = row["grad_cos"]
        rows.append(row)
    return dict(ident, close_step=count-1), rows


class PhaseTest(unittest.TestCase):
    def test_boundaries_and_unequal_episode_lengths(self):
        e1, a = episode(0, 35, 1.)
        e2, b = episode(1, 50, -1.)
        e2["close_step"] = None
        a[-1]["oracle_flow_cos"] = None
        result = phase.by_phase(PLAN, a+b, [e1, e2])
        self.assertEqual([r["phase"] for r in result], ["0_15", "15_30", "30_close"])
        self.assertEqual([r["n"] for r in result], [6, 6, 5])
        late = result[-1]
        self.assertEqual((late["episodes"], late["full5"], late["oracle_grad_n"]), (2, 5, 5))
        self.assertEqual((late["oracle_flow_episodes"], late["oracle_flow_n"]), (1, 4))
        self.assertEqual(late["oracle_flow_cos"], -1.)
        for key in ("oracle_grad_cos", "grad_cos", "gain_mm", "relative_gain_mm"):
            self.assertEqual(late[key], 0.)

    def test_partial_lookahead_and_missing_phases(self):
        e1, a = episode(0, 2, 1.)
        e2, b = episode(1, 5, -1.)
        e3, c = episode(0, 1, None, model="C_last")
        a[0]["gain_mm"] = 999.
        episodes, rows = [e1, e2, e3], a+b+c
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            phase.report(root, PLAN, rows, [dict(step=0)], episodes)
            summary = read_json(root/"summary.json")
            self.assertEqual(summary["paired_queries"], 3)
            self.assertIn("by_step", summary)
            with (root/"by_phase.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 6)
        groups = {(r["model"], r["phase"]): r for r in summary["by_phase"]}
        early = groups["aligned", "0_15"]
        self.assertEqual((early["full5"], early["partial"], early["oracle_grad_n"]), (1, 1, 2))
        self.assertEqual((early["oracle_grad_cos"], early["grad_cos"], early["gain_mm"]), (0., -1., -1.))
        self.assertIsNone(groups["C_last", "0_15"]["oracle_grad_cos"])
        missing = groups["aligned", "15_30"]
        self.assertEqual((missing["episodes"], missing["total_episodes"], missing["n"]), (0, 2, 0))
        self.assertIsNone(missing["gain_mm"])

    def test_reject_mixed_or_incomplete_paths(self):
        e, rows = episode(0, 11, 1.)
        for update in (dict(model="C_last"), dict(step=10), dict(arm="aligned_s3_h0"),
                       dict(target="bowl"), dict(oracle_grad_cos=float("nan"))):
            with self.assertRaises(ValueError):
                phase.by_phase(PLAN, [dict(rows[0], **update)] + rows[1:], [e])
        for plan in (dict(PLAN, strength=3), dict(PLAN, starts=[0, 15, 30])):
            with self.assertRaises(ValueError):
                phase.by_phase(plan, rows, [e])
        with self.assertRaises(ValueError):
            phase.by_phase(PLAN, rows, [dict(e, close_step=11)])
        with self.assertRaises(ValueError):
            phase.by_phase(PLAN, rows, [e, e])


if __name__ == "__main__":
    unittest.main()
