"""CF19 S3 diagnostic on six pick-pool tasks, five training resets each.

Source pick_scorer/cf19_layout.bash and run layout_train6 --dry-run.
This probe never calls development selection or writes into dev/test results.
"""

import argparse
import math
from pathlib import Path

from eval import cf19_online as cf
from eval.cf19_metrics import _paired
from eval.cf19_s5_probe import following_table
from pick_scorer.common import read_jsonl


# Consecutive blocks confirmed against the CF19 training layout manifest.
# Recheck membership in the frozen preference index on the machine running them.
STARTS = dict(object01=4, ood11=0, spatial01=12, spatial02=12, spatial05=4, spatial13=4)
SWAPS = (("spatial01", "spatial02"), ("spatial05", "spatial13"))
ARMS = ("baseline", "aligned_s3_h0", "C_last_s3_h0")
COUNT = 5


def training_groups(tasks, episodes):
    by_key = {tasks[t]["task_key"]: t for t in STARTS}
    if len(by_key) != len(STARTS) or any(tasks[t]["role"] != "pick_pool" for t in STARTS):
        raise ValueError("Expected six distinct pick_pool tasks")
    held = {e["split_group_id"] for e in episodes if e["split"] != "train"}
    groups = {t: {} for t in STARTS}
    for e in episodes:
        t = by_key.get(e["task_key"])
        if t is None or e["split"] != "train" or e["paired_windows"] <= 0:
            continue
        i = e["init_state_id"]
        if i not in range(STARTS[t], STARTS[t] + COUNT):
            continue
        group = e["split_group_id"]
        if (group in held or not group.startswith(tasks[t]["scene"] + "/")
                or groups[t].setdefault(str(i), group) != group):
            raise ValueError(f"Conflicting training group for {t} init={i}")
    for t, ids in groups.items():
        if len(set(ids.values())) != COUNT:
            raise ValueError(f"Need {COUNT} distinct train resets for {t} starting at {STARTS[t]}, got {sorted(ids)}")
    for a, b in SWAPS:
        if groups[a] != groups[b] or tasks[a]["target"] == tasks[b]["target"]:
            raise ValueError(f"Expected shared training resets and distinct targets for {a}/{b}")
    return groups


def prepare(root):
    # Reuse the exact weights of the completed S3 comparison, never its episodes.
    prior = cf.read_json(root / "online_s3_h0_seed7/probe.json")
    tasks = cf.catalog()
    if (prior["schema"] != cf.PROCEDURE or prior["purpose"] != "dev_layout_c_s3_v1"
            or prior["seed"] != 7 or prior["choices"] != [[3., 0]]
            or any(prior["tasks"][t] != tasks[t] for t in STARTS)):
        raise ValueError("Check the original CF19 layout S3 experiment and task definitions")
    prefs = Path(prior["preferences_dir"])
    if cf.preference_fingerprint(prefs) != prior["fingerprint"]:
        raise ValueError("The original CF19 preference index has changed")
    models = {m: prior["models"][m] for m in ("aligned", "C_last")}
    for model, info in models.items():
        if cf.file_sha256(info["path"]) != info["sha"]:
            raise ValueError(f"{model} no longer matches the S3 comparison")
    selected = training_groups(tasks, read_jsonl(prefs / "episodes.jsonl"))
    return dict(schema=cf.PROCEDURE, purpose="train6_xy_s3_v1", seed=7, choices=[[3., 0]],
                preferences_dir=str(prefs), fingerprint=prior["fingerprint"], models=models,
                tasks={t: tasks[t] for t in STARTS}, groups=selected)


def schedule(pilot):
    # Baseline shares the Aligned server. Its client disables guidance on every query.
    for arm, model in zip(ARMS, ("aligned", "aligned", "C_last")):
        for t, start in STARTS.items():
            if not pilot or t == "object01":
                yield dict(task=t, start=start, count=COUNT, model=model, arm=arm, strength=3., cap=0)


def check_groups(plan, job, rows):
    t = job["task"]
    if (len(rows) != COUNT or {str(r["init"]): r["group"] for r in rows} != plan["groups"][t]
            or any(r["task"] != t or r["arm"] != job["arm"] for r in rows)):
        raise ValueError(f"Rollouts do not match the selected training states for {t}")


def commit(dest, plan, job, directory):
    rows = cf.verify_batch(directory, plan, job)
    check_groups(plan, job, rows)
    if job["arm"] != "baseline":
        ref = dict(job, arm="baseline", model="aligned")
        _paired(cf.read_batch(dest, "train", plan, ref) + rows)
    batch = dict(job=job, plan=cf.digest(plan), directory=str(directory), rows=rows)
    receipt = cf._receipt(dest, "train", job)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        raise ValueError("Refusing to replace an existing batch: " + str(receipt))
    cf.write_json(receipt, dict(batch, digest=cf.digest(batch)))


def switches(rows):
    arms = _paired(rows)
    base = arms["baseline"]
    results = {}
    for a, b in SWAPS:
        if not any(t in (a, b) for t, _ in base):
            continue
        valid, excluded = [], {}
        for i in range(STARTS[a], STARTS[a] + COUNT):
            x, y = base[a, i], base[b, i]
            if x["status"] != "valid" or y["status"] != "valid":
                excluded[str(i)] = "invalid_initial"
            elif (x["prompt"] == y["prompt"] or x["target"] == y["target"]
                  or any(x[k] != y[k] for k in ("scene", "group", "observation", "key"))):
                excluded[str(i)] = "unpaired"
            else:
                valid.append(i)
        scores = {}
        for arm, table in arms.items():
            pairs = [(table[a, i], table[b, i]) for i in valid]
            both = sum(x["pick"] == y["pick"] == "correct" for x, y in pairs)
            picked = [(x["picked"], y["picked"]) for x, y in pairs if x["picked"] and y["picked"]]
            same = sum(i == j for i, j in picked)
            scores[arm] = dict(both_correct=both, rate=both / len(valid) if valid else None,
                               same_object=same, both_picked=len(picked))
            print(f"{a}/{b} {arm} BothCorrect={both}/{len(valid)} "
                  f"SameObject={same}/{len(picked)} (both picked) excluded={excluded}")
        results[a + "_" + b] = dict(n=len(valid), excluded=excluded, arms=scores)
    return results


def report(rows, folder):
    summary = cf.summarize(rows, folder)
    print("Pick (%)         " + " ".join(f"{arm:>16}" for arm in ARMS))
    for task, table in summary["by_task"].items():
        print(f"{task:16} " + " ".join(f"{table[a]['pick']:16.1%}" for a in ARMS))
    summary["following_changes"] = following_table(rows, summary, ARMS,
                                                  [(ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), ARMS[1:]])
    summary["instruction_swaps"] = switches(rows)
    summary["split"] = "train"
    cf.write_json(folder / "summary.json", summary)
    print("Training-state diagnostic saved:", folder / "summary.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True, help="Existing CF19 layout root")
    ap.add_argument("--pi", type=Path, required=True)
    ap.add_argument("--policy-python", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8019)
    ap.add_argument("--pause", type=float, default=5.)
    ap.add_argument("--pilot", action="store_true", help="Only Object01, reused by the six-task run")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)
    if not 0 < args.port < 65536 or not math.isfinite(args.pause) or args.pause < 0:
        ap.error("Invalid port or pause")
    plan = prepare(args.work_dir)
    dest = args.work_dir / "train6_s3_h0_seed7"
    manifest = dest / "probe.json"
    if dest.exists() and any(dest.iterdir()) and (not manifest.is_file() or cf.read_json(manifest) != plan):
        raise ValueError("Another experiment occupies " + str(dest))
    jobs = list(schedule(args.pilot))
    todo = []
    print("Checkpoints:", {m: v["epoch"] for m, v in plan["models"].items()})
    for job in jobs:
        if job["arm"] == "baseline":
            t = job["task"]
            print(t, "train", sorted(map(int, plan["groups"][t])), plan["tasks"][t]["prompt"])
        if cf._receipt(dest, "train", job).is_file():
            check_groups(plan, job, cf.read_batch(dest, "train", plan, job, verify=True))
        else:
            todo.append(job)
    print(f"Train XY S3 h0 | episodes={COUNT*len(jobs)} pending batches={len(todo)} "
          f"new episodes={COUNT*len(todo)}", flush=True)
    if args.dry_run:
        return
    if todo:
        if args.summary_only:
            raise ValueError("Missing training rollouts. Resume without --summary-only.")
        dest.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            cf.write_json(manifest, plan)
        cf.execute_batches(args, plan, todo, "cf19_train6_" + cf.digest(plan)[:8], "train",
                           lambda job, path: commit(dest, plan, job, path))
    rows = [r for job in jobs for r in cf.read_batch(dest, "train", plan, job, verify=True)]
    report(rows, dest / "reports" / ("pilot" if args.pilot else "n05"))


if __name__ == "__main__":
    main()
