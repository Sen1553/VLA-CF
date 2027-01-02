"""Three Train6 tasks. Privileged XY guidance diagnostic, never a test arm."""

import argparse
from pathlib import Path

import numpy as np

from eval import cf19_online as cf, cf19_train_probe as probe, train6_sources as sources
from eval import object02_gradients as fixed
from eval.cf19_metrics import _paired, _write_csv
from eval.cf19_s5_probe import following_table
from eval.train6_oracle_client import PROTOCOL, STRENGTHS, TASKS, check_first, direction


def schedule(tasks, strengths):
    for s in strengths:
        for t in tasks:
            yield dict(task=t, start=probe.STARTS[t], count=probe.COUNT, model="oracle",
                       arm=cf.arm_name("oracle", s, 0), strength=float(s), cap=0)


def prepare(root, dest, pi):
    train = root / "train6_s3_h0_seed7"
    source = sources.load_plan(train)
    response = sources.response(source, fixed.CALIBRATION / "jacobian.npz")
    encoder = cf.load_checkpoint(source["models"]["aligned"]["path"])[2]["encoder"]
    # Hold the plan constant across the pilot, partial strength runs and the full run.
    rows, reference = [], {}
    for job in probe.schedule(False):
        t = job["task"]
        if t not in TASKS:
            continue
        batch = cf.read_batch(train, "train", source, job, verify=True)
        probe.check_groups(source, job, batch)
        rows.extend(batch)
        if job["arm"] == "baseline":
            trajectories = sources.episodes(train, source, t, "baseline", probe.COUNT)
            reference[t] = {}
            for r in batch:
                actions = [a["action"] for a in trajectories[r["init"]]["steps"][:5]]
                check_first(np.asarray(actions), actions)
                reference[t][str(r["init"])] = dict(group=r["group"], observation=r["observation"],
                                                    first_actions=actions)
    if set(_paired(rows)) != set(probe.ARMS) or any(r["status"] != "valid" for r in rows):
        raise ValueError("Expected three complete paired Train6 control arms")
    plan = dict(schema=PROTOCOL, source=cf.digest(source), controls=cf.digest(rows),
                manifest=str((dest / "plan.json").resolve()), seed=7, pi=str(pi.resolve()),
                pi_sha=encoder["checkpoint_sha256"], model_source=encoder["model_source_sha256"],
                reference=reference, tasks={t: source["tasks"][t] for t in TASKS},
                groups={t: source["groups"][t] for t in TASKS}, **response)
    return plan, rows


def audit(directory, plan, job):
    """Recompute every privileged reference and record local gains on full chunks only."""
    result = []
    for path in sorted((directory / "trajectories").glob("*.json")):
        traj = cf.read_json(path)
        log, steps = traj["pick_guidance"], traj["steps"]
        init = log["init_state_id"]
        seen = 0
        for q in log["queries"]:
            if ("oracle" in q) != q["guidance_enabled"]:
                raise ValueError(f"Incorrect Oracle latch at {path} step {q['step']}")
            if not q["guidance_enabled"]:
                continue
            t, data = q["step"], q["oracle"]
            goal, end, start, raw, base = [np.asarray(data[key], float) for key in
                                          ("target_xy", "base_end_xy", "start_xy", "raw_xy", "base_actions")]
            expected = direction(plan["matrix"], goal, end)
            if (raw.shape != (5, 2) or not np.allclose(raw, expected, atol=1e-6, rtol=0)
                    or base.shape != (5, 7) or not np.isfinite(base).all() or start.shape != (2,)
                    or not np.isfinite(start).all()):
                raise ValueError(f"Wrong Oracle geometry or actions at {path} step {t}")
            if t == 0:
                check_first(base, plan["reference"][job["task"]][str(init)]["first_actions"])
            elif not np.allclose(start, steps[t-1]["eef_pos"][:2], rtol=0, atol=1e-5):
                raise ValueError("Oracle start differs from the live trajectory")
            seen += 1
            n = min(5, log["guided_steps"] - t)
            if not 1 <= n <= 5:
                raise ValueError("Invalid guided prefix")
            guided = np.asarray([st["action"] for st in steps[t:t+n]])
            last = np.asarray(steps[t+n-1]["eef_pos"][:2])
            if (guided.shape != (n, 7) or last.shape != (2,) or not np.isfinite(guided).all()
                    or not np.isfinite(last).all()):
                raise ValueError("Missing or nonfinite Oracle execution data")
            d0, d1, d2 = [float(1000*np.linalg.norm(pt-goal)) for pt in (start, end, last)]
            result.append(dict(arm=job["arm"], task=job["task"], init=init, step=t, executed=n,
                               zero_direction=bool(not raw.any()), start_mm=d0, base5_mm=d1, live_mm=d2,
                               base_xy_over_1=int((np.abs(base[:n, :2]) > 1).any(axis=1).sum()),
                               live_xy_over_1=int((np.abs(guided[:, :2]) > 1).any(axis=1).sum()),
                               xy_change=float(np.linalg.norm((guided - base[:n])[:, :2])),
                               gain_mm=d1-d2 if n == 5 else None, progress_mm=d0-d2 if n == 5 else None))
        if not seen or seen != log["guided_queries"]:
            raise ValueError("Missing Oracle decisions in " + str(path))
    return result


def verified(dest, plan, job, base, new_directory=None):
    path = cf._receipt(dest, "train", job)
    if new_directory is not None:
        if path.exists():
            raise ValueError(f"Receipt already exists at {path}")
        rows = cf.verify_batch(new_directory, plan, job)
    else:
        rows = cf.read_batch(dest, "train", plan, job, verify=True)
    probe.check_groups(plan, job, rows)
    _paired([r for r in base if r["task"] == job["task"]] + rows)
    directory = Path(rows[0]["directory"])
    queries = audit(directory, plan, job)
    if new_directory is not None:
        record = dict(job=job, plan=cf.digest(plan), directory=str(directory), rows=rows,
                      queries=cf.digest(queries))
        path.parent.mkdir(parents=True, exist_ok=True)
        cf.write_json(path, dict(record, digest=cf.digest(record)))
    elif cf.read_json(path)["queries"] != cf.digest(queries):
        raise ValueError(f"Changed Oracle queries for {job['arm']} {job['task']}")
    return rows, queries


def report(folder, plan, controls, verified_batches):
    rows, queries = list(controls), []
    for episodes, logs in verified_batches:
        rows.extend(episodes)
        queries.extend(logs)
    arms = list(_paired(rows))
    oracle = [a for a in arms if a.startswith("oracle_")]
    order = list(probe.ARMS) + oracle
    result = cf.summarize(rows, folder)
    print("Pick (%)         " + " ".join(f"{a:>16}" for a in order))
    for task, table in sorted(result["by_task"].items()):
        print(f"{task:16} " + " ".join(f"{table[a]['pick']:16.1%}" for a in order))
    comparisons = [(a, b) for b in oracle for a in probe.ARMS] + list(zip(oracle, oracle[1:]))
    result["following_changes"] = following_table(rows, result, order, comparisons)
    print("Oracle only | full 5-step chunks | gain vs local unguided | actual progress | fraction approaching")
    stats = {}
    for arm in oracle:
        stats[arm] = {}
        for task in sorted(result["by_task"]):
            q = [x for x in queries if x["arm"] == arm and x["task"] == task]
            full = [x for x in q if x["executed"] == 5]
            entry = dict(queries=len(q), full=len(full), zero_directions=sum(x["zero_direction"] for x in q),
                         **{k: sum(x[k] for x in q) for k in ("executed","base_xy_over_1","live_xy_over_1")})
            if full:
                gain, progress, closer = (float(np.mean(arr)) for arr in
                                          ([x["gain_mm"] for x in full], [x["progress_mm"] for x in full],
                                           [x["progress_mm"] > 0 for x in full]))
                entry.update(gain_mm=gain, progress_mm=progress, approaching=closer)
                print(f"{arm:14} {task:10} {len(full):3}/{len(q):3}   {gain:+7.2f} mm"
                      f"   {progress:+7.2f} mm  {closer:6.1%}")
            stats[arm][task] = entry
    result.update(split="train", privileged=True, protocol=PROTOCOL, plan=cf.digest(plan), local_xy=stats)
    _write_csv(folder / "queries.csv", queries)
    cf.write_json(folder / "summary.json", result)
    print("Train6 Oracle diagnostic saved:", folder / "summary.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("work-dir", "pi", "policy-python"):
        ap.add_argument("--" + flag, required=True, type=Path)
    ap.add_argument("--port", type=int, default=8019)
    ap.add_argument("--pause", type=float, default=5.)
    ap.add_argument("--pilot", action="store_true", help="Spatial05 S3, five reusable episodes")
    ap.add_argument("--strengths", choices=STRENGTHS, nargs="+", type=int, default=None)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)
    if not 0 < args.port < 65536 or not np.isfinite(args.pause) or args.pause < 0:
        ap.error("Check port and pause")
    if args.pilot and args.strengths:
        ap.error("--pilot already specifies Spatial05 S3")
    strengths = (3,) if args.pilot else tuple(sorted(set(args.strengths or STRENGTHS)))
    tasks = TASKS[:1] if args.pilot else TASKS
    dest = args.work_dir / "train6_oracle_xy_v1"
    plan, controls = prepare(args.work_dir, dest, args.pi)
    manifest = dest / "plan.json"
    if dest.exists() and any(dest.iterdir()) and (not manifest.is_file() or cf.read_json(manifest) != plan):
        raise ValueError("Incompatible Train6 Oracle plan. Preserve prior results at " + str(dest))
    if not args.summary_only:
        fixed._check_scene(plan)
        if not args.policy_python.is_file() or not all((args.pi / p).is_dir() for p in ("params", "assets")):
            raise ValueError("Check CF19_PY and CF19_PI")
    controls = [r for r in controls if r["task"] in tasks]
    base = [r for r in controls if r["arm"] == "baseline"]
    jobs = list(schedule(tasks, strengths))
    todo, complete = [], []
    for job in jobs:
        if cf._receipt(dest, "train", job).exists():
            complete.append(verified(dest, plan, job, base))
        else:
            todo.append(job)
    print("PRIVILEGED Train6 Oracle | XY unit, first close, S", strengths, "| controls", len(controls),
          "| pending batches", len(todo), "| new episodes", len(todo)*probe.COUNT, flush=True)
    for task in tasks:
        print(task, sorted(map(int, plan["groups"][task])), plan["tasks"][task]["prompt"])
    if args.dry_run:
        return
    if todo:
        if args.summary_only:
            raise ValueError("Missing Oracle batches. Resume without --summary-only.")
        dest.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            cf.write_json(manifest, plan)
        tag = "cf19_oracle_" + cf.digest(plan)[:8]
        cf.execute_batches(args, plan, todo, tag, "train",
                           lambda job, path: complete.append(verified(dest, plan, job, base, path)))
    label = ("pilot" if args.pilot else "n05" if strengths == STRENGTHS
             else "n05_" + "_".join(f"s{s}" for s in strengths))
    report(dest / "reports" / label, plan, controls, complete)


if __name__ == "__main__":
    main()
