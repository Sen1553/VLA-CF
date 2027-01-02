"""Compare Aligned and C-last at XY S7 against their matched S3 development runs."""

import argparse
import math
from pathlib import Path

from eval import cf19_layout_online as layout, cf19_online as cf, cf19_s5_probe as prior
from eval.cf19_metrics import _compare, _paired


TASKS = ("object02", "ood10", "ood15", "spatial10", "spatial15")
HEADS = ("aligned", "C_last")
REFS = layout.REFS + ("C_last_s3_h0",)
ARMS = tuple(cf.arm_name(model, 7, 0) for model in HEADS)


def prepare(root, n):
    """Verify the original dev lock, checkpoints and signed control batches."""
    s3, controls, rows = layout.prepare(root, n, "last")
    if cf.digest(cf._plan(prior.SOURCE)) != s3["source_plan"]:
        raise ValueError("The original development plan changed.")
    previous = root / "online_s3_h0_seed7"
    if cf.read_json(previous / "probe.json") != s3:
        raise ValueError("The saved S3 plan or checkpoints differ from this comparison.")
    for job in controls:
        rows.extend(cf.read_batch(previous, "dev", s3, job))
    paired = _paired(rows)
    expected = {(task, i) for task in TASKS for i in range(n)}
    if set(paired) != set(REFS) or paired["baseline"].keys() != expected:
        raise ValueError("Expected all three controls for the first N states of each development task.")
    # The manifest and rollout names stay unchanged when increasing --n.
    plan = dict(s3, purpose="dev_layout_s7_v1", choices=[[7., 0]],
                source_s3_plan=cf.digest(s3), models={m: s3["models"][m] for m in HEADS})
    jobs = [dict(j, model=m, arm=cf.arm_name(m, 7, 0), strength=7.)
            for m in HEADS for j in controls]
    return plan, jobs, rows


def verified(dest, plan, job, controls, directory=None):
    """Require matched observations and noise keys before recording or reusing a batch."""
    rows = (cf.read_batch(dest, "dev", plan, job, verify=True) if directory is None
            else cf.verify_batch(directory, plan, job))
    start = job["start"]
    ref = [r for r in controls if r["task"] == job["task"] and start <= r["init"] < start + job["count"]]
    _paired(ref + rows)
    if directory is not None:
        path = cf._receipt(dest, "dev", job)
        batch = dict(job=job, plan=cf.digest(plan), directory=str(directory), rows=rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError("Refusing to overwrite " + str(path))
        cf.write_json(path, dict(batch, digest=cf.digest(batch)))
    return rows


def report(folder, plan, rows):
    paired = _paired(rows)
    order = REFS + ARMS
    if set(paired) != set(order):
        raise ValueError("Incomplete S7 comparison.")
    result = cf.summarize(rows, folder)
    result.update(plan=cf.digest(plan), split="dev")
    comparisons = list(zip(REFS[1:], ARMS)) + [ARMS]
    for a, b in comparisons:
        result["comparisons"][a + "_to_" + b] = _compare(paired, a, b, result["by_scene"], False)
    changes = prior.following_table(rows, result, order, [("baseline", a) for a in order[1:]] + comparisons)
    others = [table for t, table in result["by_task"].items() if t != "spatial10"]
    other_mean = {a: sum(t[a]["success"] for t in others) / len(others) for a in order}
    print("Task mean excluding Spatial10:", " ".join(f"{a}={v:.1%}" for a, v in other_mean.items()))
    cf.write_json(folder / "summary.json", result)
    cf.write_json(folder / "following.json", dict(paired=changes, task_mean_except_spatial10=other_mean))
    print("Saved:", folder / "summary.json", "and following.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "pi", "policy-python"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--n", type=int, choices=range(5, 51, 5), default=10,
                    help="First N development resets per task, including completed batches.")
    ap.add_argument("--port", type=int, default=8019)
    ap.add_argument("--pause", type=float, default=5.)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)
    if not 0 < args.port < 65536 or not math.isfinite(args.pause) or args.pause < 0:
        ap.error("Check port and batch pause")
    plan, jobs, controls = prepare(args.work_dir, args.n)
    dest = args.work_dir / "online_s7_h0_seed7"
    manifest = dest / "probe.json"
    if dest.exists() and any(dest.iterdir()) and (not manifest.is_file() or cf.read_json(manifest) != plan):
        raise ValueError("Different experiment in " + str(dest))
    todo, completed = [], []
    for job in jobs:
        if cf._receipt(dest, "dev", job).exists():
            completed.extend(verified(dest, plan, job, controls))
        else:
            todo.append(job)
    print("Checkpoints:", {k: m["epoch"] for k, m in plan["models"].items()})
    print("Dev", *TASKS, f"| init=0..{args.n - 1} | seed 7, XY unit S7 h0, first close")
    print("Reused controls:", len(controls), "| verified S7:", len(completed),
          "| pending batches:", len(todo), "| new episodes:", sum(j["count"] for j in todo), flush=True)
    if todo:
        if args.summary_only:
            raise ValueError("Missing S7 batches. Resume without --summary-only.")
        if (not args.policy_python.is_file() or not (args.pi / "params").is_dir()
                or cf.preference_fingerprint(plan["preferences_dir"]) != plan["fingerprint"]):
            raise ValueError("Check CF19_PY, the CF19_PI checkpoint and the original preference cache.")
    if args.dry_run:
        return
    if todo:
        dest.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            cf.write_json(manifest, plan)
        cf.execute_batches(args, plan, todo, "cf19_layout_s7_" + cf.digest(plan)[:8], "dev",
                           lambda job, path: completed.extend(verified(dest, plan, job, controls, path)))
    report(dest / "reports" / f"n{args.n:02d}", plan, controls + completed)


if __name__ == "__main__":
    main()
