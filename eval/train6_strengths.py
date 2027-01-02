"""Pair Aligned and C-last S5/S7 with the three completed Train6 Oracle tasks."""

import argparse
import math
from pathlib import Path

from eval import cf19_online as cf, cf19_train_probe as probe, train6_oracle as oracle
from eval.cf19_metrics import _compare, _paired
from eval.cf19_s5_probe import following_table


HEADS = ("aligned", "C_last")
STRENGTHS = (5, 7)


def schedule(strengths):
    """Keep all three batches for a single server together."""
    for strength in strengths:
        for model in HEADS:
            for task in oracle.TASKS:
                yield dict(task=task, start=probe.STARTS[task], count=probe.COUNT,
                           model=model, arm=cf.arm_name(model, strength, 0),
                           strength=float(strength), cap=0)


def prepare(root, pi):
    # Reconstruct the original control plan and check the frozen weights, simulator
    # assets, training groups and baseline query keys against the original logs.
    prior = root / "train6_oracle_xy_v1"
    ref, controls = oracle.prepare(root, prior, pi)
    source = cf.read_json(root / "train6_s3_h0_seed7/probe.json")
    if cf.digest(source) != ref["source"] or cf.read_json(prior / "plan.json") != ref:
        raise ValueError("The Train6 S3 or Oracle plan changed. Check the original paths and weights.")
    base = [r for r in controls if r["arm"] == "baseline"]
    for job in oracle.schedule(oracle.TASKS, oracle.STRENGTHS):
        rows, _ = oracle.verified(prior, ref, job, base)
        controls.extend(rows)
    _paired(controls)
    # Only normal guided servers will be launched. Keep the plan independent
    # of --strengths so either subset can be resumed by the full command.
    plan = dict(schema=cf.PROCEDURE, purpose="train6_strengths_xy_v1", seed=source["seed"],
                tasks=ref["tasks"], groups=ref["groups"], models=source["models"],
                preferences_dir=source["preferences_dir"], choices=[[s, 0] for s in STRENGTHS],
                source=ref["source"], oracle_plan_sha=cf.digest(ref), controls=cf.digest(controls))
    return plan, controls


def verified(dest, plan, job, base, directory=None):
    path = cf._receipt(dest, "train", job)
    rows = (cf.read_batch(dest, "train", plan, job, verify=True) if directory is None
            else cf.verify_batch(directory, plan, job))
    probe.check_groups(plan, job, rows)
    _paired([r for r in base if r["task"] == job["task"]] + rows)
    if directory is not None:
        record = dict(job=job, plan=cf.digest(plan), directory=str(directory), rows=rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError("Refusing to overwrite " + str(path))
        cf.write_json(path, dict(record, digest=cf.digest(record)))
    return rows


def report(folder, plan, rows, strengths):
    arms = _paired(rows)
    order = ["baseline"]
    comparisons = []
    previous = None
    for s in (3,) + strengths:
        group = [cf.arm_name(m, s, 0) for m in HEADS + ("oracle",)]
        aligned, last, ref = group
        order.extend(group)
        comparisons.extend([(aligned, last), (aligned, ref), (last, ref)])
        if previous:
            comparisons.extend(zip(previous, group))
        previous = group
    if set(arms) != set(order) or len(arms["baseline"]) != len(oracle.TASKS) * probe.COUNT:
        raise ValueError("Incomplete Train6 comparison")
    result = cf.summarize(rows, folder)
    result.update(plan=cf.digest(plan), split="train", strengths=[3, *strengths],
                  privileged_arms=[a for a in order if a.startswith("oracle_")])
    print("Pick (%)         " + " ".join(f"{a:>16}" for a in order))
    for t, metrics in result["by_task"].items():
        print(f"{t:16} " + " ".join(f"{metrics[a]['pick']:16.1%}" for a in order))
    for a, b in comparisons:
        result["comparisons"][a + "_to_" + b] = _compare(arms, a, b, result["by_scene"], False)
    changes = [("baseline", arm) for arm in order[1:]] + comparisons
    result["following_changes"] = following_table(rows, result, order, changes)
    cf.write_json(folder / "summary.json", result)
    print("Train6 strength diagnostic saved:", folder / "summary.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "pi", "policy-python"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--port", type=int, default=8019)
    ap.add_argument("--pause", type=float, default=5.)
    ap.add_argument("--strengths", type=int, choices=STRENGTHS, nargs="+", default=STRENGTHS)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)
    if not 0 < args.port < 65536 or not math.isfinite(args.pause) or args.pause < 0:
        ap.error("Check port and batch pause")
    strengths = tuple(sorted(set(args.strengths)))
    root = args.work_dir
    dest = root / "train6_strengths_xy_v1"
    manifest = dest / "plan.json"
    plan, controls = prepare(root, args.pi)
    if not args.summary_only and (not args.policy_python.is_file() or
                                  any(not (args.pi / folder).is_dir() for folder in ("params", "assets"))):
        raise ValueError("Check CF19_PY and the original CF19_PI checkpoint directory")
    if dest.exists() and any(dest.iterdir()) and (not manifest.is_file() or cf.read_json(manifest) != plan):
        raise ValueError("Different experiment in " + str(dest))
    base = [r for r in controls if r["arm"] == "baseline"]
    todo, completed = [], []
    for job in schedule(strengths):
        if cf._receipt(dest, "train", job).exists():
            completed.extend(verified(dest, plan, job, base))
        else:
            todo.append(job)
    print("Checkpoints:", {k: v["epoch"] for k, v in plan["models"].items()})
    for t in oracle.TASKS:
        print(t, sorted(map(int, plan["groups"][t])), plan["tasks"][t]["prompt"])
    print("Train6 XY unit, seed 7, first close | strengths", strengths, "| controls", len(controls),
          "| pending batches", len(todo), "| new episodes", len(todo) * probe.COUNT, flush=True)
    if args.dry_run:
        return
    if todo:
        if args.summary_only:
            raise ValueError("Missing strength batches. Resume without --summary-only.")
        dest.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            cf.write_json(manifest, plan)
        cf.execute_batches(args, plan, todo, "cf19_train6_strengths_" + cf.digest(plan)[:8], "train",
                           lambda job, path: completed.extend(verified(dest, plan, job, base, path)))
    use = set(probe.ARMS) | {cf.arm_name("oracle", s, 0) for s in (3,) + strengths}
    selected = [r for r in controls if r["arm"] in use]
    label = "n05" if strengths == STRENGTHS else f"n05_s{strengths[0]}"
    report(dest / "reports" / label, plan, selected + completed, strengths)


if __name__ == "__main__":
    main()
