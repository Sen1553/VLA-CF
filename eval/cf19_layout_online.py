"""Paired C best/last S3 and C-last S5 probes on the five CF19 development tasks."""

import argparse
from pathlib import Path

from eval import cf19_online as cf
from eval import cf19_s5_probe as prior
from eval.cf19_layout_probe import verify_heads
from eval.cf19_metrics import _paired, summarize
from pick_scorer.fixed_prompt_gradients import validate_checkpoints


REFS = ("baseline", "aligned_s3_h0")
HEADS = ("C_best", "C_last")


def check_models(source, root):
    ref = source["models"]["aligned"]
    paths = dict(aligned=Path(ref["path"]), C_best=root/"C/best.npz", C_last=root/"C/last.npz")
    records = validate_checkpoints(paths)
    g = records["aligned"]["training_config"]["gradient_alignment"]
    verify_heads(records, dict(jacobian_sha=g["model_sha256"], calibration=g["plan_id"]))
    models = {k: dict(path=str(p.resolve()), sha=cf.file_sha256(p), epoch=records[k]["epoch"])
              for k, p in paths.items()}
    if models["aligned"] != ref or records["aligned"]["preferences_fingerprint"] != source["fingerprint"]:
        raise ValueError("Original Aligned checkpoint or training data changed.")
    for name, tag in zip(("aligned",) + HEADS, ("base", "C", "C_last")):
        path = root / f"val_{tag}.json"
        if path.exists():
            val = cf.read_json(path)
            if (val["checkpoint_sha256"] != models[name]["sha"]
                    or val["checkpoint_epoch"] != models[name]["epoch"]):
                raise ValueError(f"{name} no longer matches {path}")
    return models


def prepare(root, n, only):
    source, lock, base = prior.load_references(n, REFS)
    if (lock["strength"], lock["cap"]) != (3.0, 0):
        raise ValueError("Expected the original development selection of S3, no step cap.")
    plan = dict(source, models=check_models(source, root), choices=[[3., 0]],
                source_plan=cf.digest(source), source_report=lock["development"],
                purpose="dev_layout_c_s3_v1")
    # Keep the plan independent of the requested subset to support incremental runs.
    template = [j for j in cf.schedule(source, "dev", plan["choices"])
                if j["arm"] == REFS[1] and j["start"] < n]
    heads = HEADS if only is None else ("C_" + only,)
    jobs = [dict(j, model=k, arm=cf.arm_name(k, 3., 0)) for k in heads for j in template]
    return plan, jobs, base


def prepare_last_s5(root, n):
    """Keep the matched S3 controls and only launch C-last at strength five."""
    s3, controls, base = prepare(root, n, "last")
    previous = root / "online_s3_h0_seed7"
    if cf.read_json(previous/"probe.json") != s3:
        raise ValueError("The saved S3 plan or checkpoints differ from this comparison.")
    jobs = []
    for control in controls:
        base.extend(cf.read_batch(previous, "dev", s3, control))
        jobs.append(dict(control, strength=5., arm=cf.arm_name("C_last", 5., 0)))
    if set(_paired(base)) != set(REFS + ("C_last_s3_h0",)):
        raise ValueError("Incomplete C-last S3 controls.")
    plan = dict(s3, choices=[[5., 0]], purpose="dev_layout_c_last_s5_v1",
                source_s3_plan=cf.digest(s3), models={"C_last": s3["models"]["C_last"]})
    return plan, jobs, base


def report(rows, folder, strength=3):
    summary = summarize(rows, folder)
    refs = REFS + ("C_last_s3_h0",) if strength == 5 else REFS
    arms = tuple(cf.arm_name(k, strength, 0) for k in HEADS if cf.arm_name(k, strength, 0) in summary["overall"])
    comparisons = [(ref, arm) for ref in refs for arm in arms]
    if len(arms) == 2:
        comparisons.append(arms)
    changes = prior.following_table(rows, summary, refs + arms, comparisons)
    # A secondary check for improvement beyond the previously dominant task.
    others = {t: table for t, table in summary["by_task"].items() if t != "spatial10"}
    other_mean = {a: sum(t[a]["success"] for t in others.values()) / len(others) for a in refs + arms}
    print("Task mean excluding Spatial10:", " ".join(f"{a}={v:.1%}" for a, v in other_mean.items()))
    cf.write_json(folder/"following.json", dict(paired=changes, task_mean_except_spatial10=other_mean))
    print("Saved:", folder/"summary.json", "and following.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True, help="Layout root containing C/")
    ap.add_argument("--n", type=int, choices=range(5, 51, 5), default=5,
                    help="First N initial states per task, including completed batches.")
    ap.add_argument("--only", choices=("best", "last"), help="Run just one checkpoint.")
    ap.add_argument("--strength", type=int, choices=(3, 5), default=3,
                    help="Strength 5 runs only C-last and reuses its saved S3 controls.")
    ap.add_argument("--pi", type=Path, required=True)
    ap.add_argument("--policy-python", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8019)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate checkpoints and count pending episodes.")
    mode.add_argument("--summary-only", action="store_true", help="Recheck saved rollouts without new launches.")
    args = ap.parse_args(argv)
    if not 0 < args.port < 65536:
        ap.error("Invalid policy server port")
    if args.strength == 5:
        if args.only == "best":
            ap.error("The S5 probe only evaluates C-last.")
        plan, jobs, base = prepare_last_s5(args.work_dir, args.n)
    else:
        plan, jobs, base = prepare(args.work_dir, args.n, args.only)
    dest = args.work_dir / f"online_s{args.strength}_h0_seed7"
    manifest = dest / "probe.json"
    if dest.exists() and any(dest.iterdir()) and (not manifest.is_file() or cf.read_json(manifest) != plan):
        raise ValueError(f"Refusing to mix experiments under {dest}")
    todo = []
    for job in jobs:
        if cf._receipt(dest, "dev", job).exists():
            cf.read_batch(dest, "dev", plan, job)
        else:
            todo.append(job)
    print("Checkpoints:", {k: m["epoch"] for k, m in plan["models"].items()})
    print(f"Dev 5 tasks, seed 7, XY S{args.strength} h0 | reused controls:", len(base),
          "| new episodes:", sum(j["count"] for j in todo), "| pending batches:", len(todo), flush=True)
    if args.dry_run:
        return
    if todo:
        if args.summary_only:
            raise ValueError("Incomplete comparison. Resume without --summary-only.")
        prior.run_jobs(args, plan, todo, base, destination=dest, tag_suffix=f"layout_s{args.strength}")
    rows = list(base)
    for job in jobs:
        rows.extend(cf.read_batch(dest, "dev", plan, job, verify=True))
    suffix = "_" + args.only if args.only and args.strength == 3 else ""
    report(rows, dest/"reports"/f"n{args.n:02d}{suffix}", args.strength)


if __name__ == "__main__":
    main()
