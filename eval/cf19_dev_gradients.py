"""Object02 layout intervention and fixed-action prompt diagnostics on CF19 development tasks."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from eval import cf19_online as cf, object02_gradients as fixed
from eval import object02_gradient_metrics as metrics
from eval.cf19_dev_prompts import DEV_TASKS, candidates
from eval.cf19_metrics import _write_csv
from pick_scorer.common import write_json


DEFAULTS = {"swap": fixed.axes.RUN / "object02_swap_xy_v2",
            "dev": fixed.axes.RUN / "dev_prompt_gradients_v1"}
CONTROL = "object02"
OTHERS = tuple(name for name in DEV_TASKS if name != CONTROL)


def plans(experiment, starts, atol):
    dev, base = fixed.source_plan(starts, atol)
    if experiment == "swap":
        return dev, base, {CONTROL: dict(base, schema="cf19_object02_swap_xy_v2", name=CONTROL,
                                        swap_reference="post_warmup_body_xy",
                                        swap_xy=[fixed.IDS[0], fixed.IDS[2]], original=cf.digest(base))}
    catalog = cf.catalog()
    results = {}
    for name in OTHERS:
        spec, local = dev["tasks"][name], catalog[name]
        text = (cf.LIB / "bddl_files" / local["task_key"]).read_text(encoding="utf-8")
        if spec != dict(local, bddl=hashlib.sha256(text.encode()).hexdigest()):
            raise ValueError("Development task changed: " + name)
        ids, prompts = candidates(name, spec)
        results[name] = dict(base, schema="cf19_dev_prompt_gradients_v1", name=name,
                             task=spec, object_ids=ids, prompts=prompts)
    return dev, base, results


def cases(root, plan, n, verify_frames=False):
    """Check provenance and coverage before pooling. Summary needs no renderer or frame arrays."""
    if fixed._load(root / "plan.json") != plan:
        raise ValueError(f"Unexpected plan at {root}; check starts, tolerance and model identities")
    result = []
    groups = set()
    for init in range(n):
        frame, receipt, scores = fixed._paths(root, init)
        case = fixed._load(scores, init=init, plan=cf.digest(plan))
        starts = [w["step"] for w in case["windows"]]
        if (case["group"] in groups or any(w["init"] != init for w in case["windows"])
                or sorted(starts + [r["step"] for r in case["skipped"]]) != plan["starts"]):
            raise ValueError("Missing or repeated window or initial state in " + str(scores))
        groups.add(case["group"])
        if verify_frames:
            rec = fixed._load(receipt, init=init, plan=case["plan"], group=case["group"],
                              starts=starts, skipped=case["skipped"])
            fixed._verify_frames(frame, rec)
            if case["receipt"] != cf.digest(rec):
                raise ValueError(f"Frame receipt differs from original scores at init={init}")
        result.append(case)
    return result


def swap_episodes(dev, controls, root):
    for init, traj in fixed.baseline(dev, len(controls)):
        rec = fixed._load(fixed._paths(root, init)[1], source=cf.digest(traj),
                          group=traj["pick_guidance"]["split_group_id"])
        if cf.digest(rec) != controls[init]["receipt"]:
            raise ValueError(f"Original Object02 log differs from cached control init={init}")
        yield init, traj


def paired_capture(root):
    from eval.object02_swap_replay import capture_swap

    def capture(scene, spec, traj, starts, ids, atol):
        init = traj["pick_guidance"]["init_state_id"]
        frame, meta, _ = fixed._paths(root, init)
        fixed._load(meta, starts=starts)
        rows = capture_swap(scene, spec, traj, starts, ids, atol)
        with np.load(frame, allow_pickle=False) as original:
            fields = {key: original[key] for key in fixed.INPUTS + fixed.EVIDENCE}
        for i, row in enumerate(rows):
            if "skip_reason" in row:
                continue
            # No score comparison unless replay regenerated the exact original observation.
            for key in ("image", "wrist_image"):
                if not np.array_equal(row["original_" + key], fields[key][i]):
                    raise ValueError(f"Original {key} changed at init={init} step={starts[i]}")
            if np.array_equal(row["image"], fields["image"][i]):
                raise ValueError(f"Swap left main image unchanged at init={init} step={starts[i]}")
            if not np.array_equal(row["actions"], fields["actions"][i]):
                raise ValueError(f"Swapped actions differ at init={init} step={starts[i]}")
            expected = fields["goals"][i].copy()
            expected[[0, 2], :2] = expected[[2, 0], :2]
            for key in ("goals", "start_eef", "endpoint", "state"):
                ref = expected if key == "goals" else fields[key][i]
                if not np.allclose(row[key], ref, atol=atol, rtol=0):
                    raise ValueError(f"Swapped {key} not paired at init={init} step={starts[i]}")
        return rows
    return capture


def _task_summary(plan, records, name, model):
    target, source = plan["object_ids"][:2]
    windows = [w for case in records for w in case["windows"]]
    matrix = np.asarray(plan["matrix"], float)
    predictions, comparisons = [], []
    for window in windows:
        rows, pairs = metrics.measure(matrix, window, model, plan["object_ids"])
        predictions.append(rows[0])
        comparisons.append(pairs[0])  # requested instruction vs the original training instruction
    return dict(task=name, source_scene=plan["task"]["scene"], model=model, target=target, source=source,
                states=len({w["init"] for w in windows}), windows=len(windows),
                skipped=sum(len(c["skipped"]) for c in records),
                own_cos=metrics._mean(predictions, "own_cos"), gap=metrics._mean(predictions, "gap"),
                own_win=metrics._mean(predictions, "own_win"), both_win=metrics._mean(comparisons, "both_win"),
                grad_cos=metrics._mean(comparisons, "grad_cos"), ref_cos=metrics._mean(comparisons, "reference_cos"))


def dev_report(folder, tasks):
    """Keep tasks separate. Source layouts and some reset states are shared."""
    results, rows = {}, []
    for name, (plan, records) in tasks.items():
        results[name] = metrics.report(folder / name, plan, records, names=plan["object_ids"])
        rows.extend(_task_summary(plan, records, name, model) for model in plan["models"])
    print("Requested goal | both_win compares requested vs source | rates in %")
    print("Task       model    states windows skipped  own_cos    gap  own_win both_win grad_cos ref_cos")
    for r in rows:
        print("{task:10} {model:8} {states:5} {windows:7} {skipped:7}   ".format(**r)
              + metrics._fmt(r["own_cos"]) + " " + metrics._fmt(r["gap"])
              + f' {r["own_win"]:7.1%} {r["both_win"]:8.1%}   '
              + metrics._fmt(r["grad_cos"]) + "  " + metrics._fmt(r["ref_cos"]))
    _write_csv(folder / "tasks.csv", rows)
    write_json(folder / "summary.json", dict(tasks=results, requested=rows,
               source_scenes=sorted({r["source_scene"] for r in rows})))
    print("Saved:", folder / "summary.json", "and tasks.csv")


def run(args):
    swap = args.experiment == "swap"
    dev, original, task_plans = plans(args.experiment, args.starts, args.atol)
    preparing = args.stage in ("check", "prepare")
    if args.stage in ("check", "score") and (args.pi is None or not all(
            (args.pi / part).is_dir() for part in ("params", "assets"))):
        raise ValueError("Set CF19_PI to the pi05_libero directory containing params and assets")
    if preparing:
        calibration = fixed._check_scene(original)
    controls = None
    if swap:
        controls = cases(args.original_dir, original, args.n, verify_frames=preparing)
    elif not preparing and (args.original_dir / "plan.json").is_file():
        # Include the already-scored Object02 only when it has matching settings and full coverage.
        if (fixed._load(args.original_dir / "plan.json") == original and
                all(fixed._paths(args.original_dir, i)[2].exists() for i in range(args.n))):
            controls = cases(args.original_dir, original, args.n)
    scorer = None
    collected = {}
    for name, plan in task_plans.items():
        root = args.work_dir if swap else args.work_dir / name
        child = argparse.Namespace(**dict(vars(args), work_dir=root))
        print(args.stage, name, "swap XY" if swap else "baseline", plan["object_ids"])
        if preparing:
            if swap:
                episodes = swap_episodes(dev, controls, args.original_dir)
                capture = paired_capture(args.original_dir)
            else:
                from eval.object02_fixed_replay import capture
                episodes = fixed.baseline(dev, args.n, name)
            fixed.prepare_cache(child, plan, calibration, episodes, capture)
            continue
        if fixed._load(root / "plan.json") != plan:
            raise ValueError("Use the same settings as prepare for " + name)
        if args.stage == "score":
            scorer = fixed.score(child, plan, scorer)
        collected[name] = (plan, cases(root, plan, args.n))
    if preparing:
        return
    folder = args.work_dir / "reports" / f"n{args.n:02d}"
    if swap:
        from eval.object02_swap_metrics import report
        plan, swapped = collected[CONTROL]
        report(folder, plan, controls, swapped)
    else:
        if controls:
            collected = {CONTROL: (original, controls), **collected}
        dev_report(folder, collected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("swap", "dev"))
    parser.add_argument("stage", choices=("check", "prepare", "score", "summary"))
    parser.add_argument("--n", type=int, default=50, help="First N development initial states per task")
    parser.add_argument("--starts", type=int, nargs="+", default=[0, 15, 30])
    parser.add_argument("--atol", type=float, default=1e-5, help="Replay tolerance in metres")
    parser.add_argument("--pi", type=Path)
    parser.add_argument("--original-dir", type=Path, default=fixed.DEST, help="Existing Object02 control")
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args(argv)
    args.work_dir = args.work_dir or DEFAULTS[args.experiment]
    if (not 1 <= args.n <= 50 or args.starts != sorted(set(args.starts)) or any(
            t < 0 or t % 5 for t in args.starts) or not np.isfinite(args.atol) or args.atol < 0):
        parser.error("Use n=1..50, ordered unique nonnegative multiples of 5 and a finite nonnegative atol")
    if args.work_dir.resolve() == args.original_dir.resolve():
        parser.error("The original experiment is read-only. Choose a separate --work-dir.")
    run(args)


if __name__ == "__main__":
    main()
