"""Read-only paired development comparison across XY S3, S5 and S7."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

from eval import cf19_dev_s7 as s7, cf19_layout_online as layout
from eval import cf19_online as cf, cf19_s5_probe as prior
from eval.cf19_metrics import _compare, _paired


STRENGTHS = (3, 5, 7)
ORDER = ("baseline",) + tuple(cf.arm_name(m, s, 0) for m in s7.HEADS for s in STRENGTHS)


def _collect(dest, plan, jobs, controls, *, required=False):
    """Check receipt integrity and pairing even for a partially completed sweep."""
    manifest = dest / "probe.json"
    if required and not manifest.is_file():
        raise FileNotFoundError("Missing Aligned S5 plan " + str(manifest))
    if dest.exists() and any(dest.iterdir()) and (not manifest.is_file() or cf.read_json(manifest) != plan):
        raise ValueError("Different or incomplete development plan in " + str(dest))
    rows, pending = [], []
    for job in jobs:
        if not cf._receipt(dest, "dev", job).is_file():
            pending.append(job)
            continue
        batch = cf.read_batch(dest, "dev", plan, job)
        indices = range(job["start"], job["start"] + job["count"])
        ref = [r for r in controls if r["task"] == job["task"] and r["init"] in indices]
        if (len(batch) != job["count"] or any(r["arm"] != job["arm"] for r in batch)
                or set(_paired(ref + batch)) != set(s7.REFS + (job["arm"],))):
            raise ValueError("Incorrect development batch " + str(job))
        rows.extend(batch)
    if required and pending:
        raise FileNotFoundError("Missing Aligned S5 batch " + str(cf._receipt(dest, "dev", pending[0])))
    return rows, pending


def prepare(root, n):
    plan7, jobs7, controls = s7.prepare(root, n)
    plan5, jobs5, base5 = layout.prepare_last_s5(root, n)
    if plan7["source_s3_plan"] != plan5["source_s3_plan"] or base5 != controls:
        raise ValueError("C-last S5 and S7 have different S3 controls")
    # Reconstruct the historical S5 plan without requiring unrelated Full rollouts.
    source = cf.read_json(prior.SOURCE / "plan.json")
    if cf.digest(source) != plan7["source_plan"] or source["models"]["aligned"] != plan7["models"]["aligned"]:
        raise ValueError("Aligned S5 and S7 must share the same development source and checkpoint")
    old = dict(source, choices=[[5., 0]], source_plan=plan7["source_plan"],
               source_report=plan7["source_report"], purpose="dev_probe_s5_v1")
    historical = [j for j in cf.schedule(old, "dev", old["choices"])
                  if j["arm"] == "aligned_s5_h0" and j["start"] < n]
    try:
        aligned5, _ = _collect(prior.DEST, old, historical, controls, required=True)
    except FileNotFoundError as exc:
        raise ValueError(f"{exc}. Restore probe.json and dev/batches/aligned_s5_h0 under {prior.DEST} "
                         f"or check missing S5 runs with 's5_probe --n {n} --dry-run'.") from exc
    last5, missing5 = _collect(root / "online_s5_h0_seed7", plan5, jobs5, controls)
    new7, missing7 = _collect(root / "online_s7_h0_seed7", plan7, jobs7, controls)
    rows = controls + aligned5 + last5 + new7
    todo = missing5 + missing7
    needed = sum(j["count"] for j in todo)
    if len(rows) + needed != len(ORDER) * len(s7.TASKS) * n:
        raise ValueError("Incomplete development schedule")
    print(f"Dev S3/S5/S7 | n={n} per task | signed rows: {len(rows)} | "
          f"pending batches: {len(todo)} | new episodes: {needed}")
    for arm in ("C_last_s5_h0", *s7.ARMS):
        print(arm, "new episodes:", sum(j["count"] for j in todo if j["arm"] == arm))
    sources = dict(s3=plan7["source_s3_plan"], aligned_s5=cf.digest(old),
                   C_last_s5=cf.digest(plan5), s7=cf.digest(plan7))
    return rows, todo, sources


def report(folder, rows, sources):
    arms = _paired(rows)
    if set(arms) != set(ORDER):
        raise ValueError("Expected baseline and both heads at S3, S5 and S7")
    result = cf.summarize(rows, folder)
    comparisons = [(cf.arm_name(m, a, 0), cf.arm_name(m, b, 0))
                   for m in s7.HEADS for a, b in combinations(STRENGTHS, 2)]
    comparisons.extend((cf.arm_name("aligned", s, 0), cf.arm_name("C_last", s, 0)) for s in STRENGTHS)
    for a, b in comparisons:
        result["comparisons"][a + "_to_" + b] = _compare(arms, a, b, result["by_scene"], False)
    changes = prior.following_table(rows, result, ORDER, [("baseline", a) for a in ORDER[1:]] + comparisons)
    other = {a: mean(table[a]["success"] for t, table in result["by_task"].items() if t != "spatial10")
             for a in ORDER}
    print("Task mean excluding Spatial10:", " ".join(f"{a}={v:.1%}" for a, v in other.items()))
    following = dict(paired=changes, task_mean_except_spatial10=other)
    result.update(split="dev", strengths=list(STRENGTHS), source_plans=sources, following=following)
    cf.write_json(folder / "summary.json", result)
    cf.write_json(folder / "following.json", following)
    print("Saved:", folder / "summary.json", "and following.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, choices=range(5, 51, 5), default=10)
    ap.add_argument("--dry-run", action="store_true", help="Check saved controls and count pending episodes")
    args = ap.parse_args(argv)
    rows, todo, sources = prepare(args.work_dir, args.n)
    if args.dry_run:
        return
    if todo:
        raise ValueError(f"Run layout_s5 --n {args.n} and cf19_dev_s7 --n {args.n} before merging results")
    report(args.work_dir / "online_strengths_xy_v1" / "reports" / f"n{args.n:02d}", rows, sources)


if __name__ == "__main__":
    main()
