"""Run paired Aligned strength / action-duration ablations against the MT6 reference."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

from eval.compare_online_scorers import _load
from eval.online_pick_guidance import check_step_limit, output_tags
from pick_scorer.common import file_sha256, read_json, write_json


CONTROL = ("target", "protocol", "baseline", "baseline_object", "baseline_success")
ARMS = ("baseline", "full", "aligned")


def _key(row):
    return row["suite"], row["task_id"], row["init_state_id"]


def references(root, checkpoint, tasks):
    """Use the verified MT6 controls, including their exact unassisted action hashes."""
    digest = file_sha256(checkpoint)
    refs = {}
    for task in tasks:
        data = read_json(root / task / "online.json")
        conf, settings = data["config"], data["settings"]["aligned"]
        required = dict(guidance_axes="xy", guidance_normalization="unit", guidance_strength=5,
                        guidance_max_time=.5, guidance_stop="client_first_close_v1", seed=7,
                        scorer_sha256=digest, sampling_num_steps=10, scorer_state_mode="none")
        if (data["schema"] != "pick_online_scorers_v1" or settings.get("guidance_max_steps")
                or any(settings.get(k) != v for k, v in required.items())
                or conf["guidance_stop"] != "first_close" or conf["replan_steps"] != 5
                or conf["seed"] != 7 or conf["policy"] != "pi05_libero"):
            raise ValueError(f"{task}: expected the original MT6 s5 first-close Aligned reference")
        if refs:
            prev = next(iter(refs.values()))
            if prev["config"] != conf or prev["settings"] != data["settings"]:
                raise ValueError(f"{task}: inconsistent MT6 reference configuration")
        rows = data["episodes"]
        if (len(rows) != 5 or {e["init_state_id"] for e in rows} != set(range(25, 30))
                or len({e["protocol"]["split_group_id"] for e in rows}) != 5
                or any(e["suite"].replace("libero_cf_", "") + f'{e["task_id"]+1:02d}' != task
                       or not e["protocol"]["baseline_actions_sha256"] for e in rows)):
            raise ValueError(f"{task}: expected the five original paired states 25–29")
        refs[task] = data
    return refs


def setting(ref, strength, limit):
    check_step_limit(limit, "first_close")
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError("Choose a finite positive strength")
    result = dict(ref["settings"]["aligned"], guidance_strength=strength)
    if limit:
        result["guidance_max_steps"] = limit
    return result


def _directory(model_name, settings):
    args = SimpleNamespace(guidance_stop="first_close", guidance_max_steps=settings.get("guidance_max_steps", 0),
                           seed=7, replan_steps=5)
    tag, _ = output_tags(args, settings, "guided")
    return Path("rollouts") / model_name / tag


def verify(directory, ref, expected, checkpoint):
    """Allow just the requested strength and duration to vary relative to s5."""
    rows, conf, settings = _load(directory, checkpoint)
    if settings != expected or conf != ref["config"]:
        raise ValueError(f"{directory}: wrong server or simulator settings")
    if set(rows) != {_key(e) for e in ref["episodes"]}:
        raise ValueError(f"{directory}: different initial states")
    for prev in ref["episodes"]:
        item = rows[_key(prev)]
        if any(item[k] != prev[k] for k in CONTROL):
            raise ValueError(f"{_key(prev)}: different target, prompt, state or baseline actions/outcome")
        if item["guided_steps"] is None:
            raise ValueError(f"{directory}: missing guided step count, update the evaluation client")
        if expected["guidance_strength"] == 5 and not math.isclose(
                item["first5_xy_l2"], prev["aligned_first5_xy_l2"], rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"{_key(prev)}: first XY change differs before the stopping intervention")
    return rows


def run_task(root, task, ref, checkpoint, strength, limit, dry_run):
    settings = setting(ref, strength, limit)
    if settings == ref["settings"]["aligned"]:
        print(task, "using existing s5 first-close results")
        return
    name = f"{root.name}_{task}_sweep"
    directory = _directory(name, settings)
    if not any(directory.glob("*/paired_guidance.json")):
        episode = ref["episodes"][0]
        cmd = [sys.executable, "-u", "-m", "eval.main_cf", "--args.host", "127.0.0.1", "--args.port", "8001",
               "--args.task_suite_name", episode["suite"], "--args.starting_task_id", str(episode["task_id"]),
               "--args.num_tasks", "1", "--args.init_state_start", "25", "--args.num_trials_per_task", "5",
               "--args.guidance_arm", "paired", "--args.guidance_stop", "first_close",
               "--args.guidance_max_steps", str(limit), "--args.expected_guidance_strength", str(strength),
               "--args.expected_scorer_sha256", settings["scorer_sha256"], "--args.replan_steps", "5",
               "--args.seed", "7", "--args.expected_modality", "vision_language",
               "--args.low_load", "--args.model_name", name]
        print("Starting" if not dry_run else "Dry run", directory, flush=True)
        if dry_run:
            print(" ".join(cmd))
            return
        # Release the simulator and renderer after each five-state task.
        subprocess.run(cmd, check=True)
    rows = verify(directory, ref, settings, checkpoint)
    print("Verified", directory, "pick", sum(r["guided"] == "correct" for r in rows.values()), "/ 5")


def _record(task, e, arm, result=None):
    item = result if result is not None else e
    return dict(task=task, init=e["init_state_id"], target=e["target"], baseline=e["baseline"],
                s5=e["aligned"], pick=item[arm], picked_object=item[arm + "_object"],
                success=item[arm + "_success"], xy_l2=(item["first5_xy_l2"] if result is not None
                else e.get(arm + "_first5_xy_l2")), guided_steps=item.get("guided_steps"),
                end_reason=item.get("guidance_end_reason"))


def stats(label, task, rows):
    def good(x):
        return x == "correct"

    diffs = [x["xy_l2"] for x in rows if x["xy_l2"] is not None]
    steps = [x["guided_steps"] for x in rows if x["guided_steps"] is not None]
    result = dict(setting=label, task=task, n=len(rows), pick=sum(good(r["pick"]) for r in rows),
                  success=sum(r["success"] for r in rows), no_pick=sum(r["pick"] == "no_pick" for r in rows),
                  xy_median=median(diffs) if diffs else None, steps_median=median(steps) if steps else None,
                  cap_hits=sum(r["end_reason"] == "max_steps" for r in rows) if steps else None)
    for arm in ("baseline", "s5"):
        result["wins_vs_" + arm] = sum(not good(r[arm]) and good(r["pick"]) for r in rows)
        result["losses_vs_" + arm] = sum(good(r[arm]) and not good(r["pick"]) for r in rows)
    return result


def summarize(root, refs, checkpoint):
    groups = {}
    for task, ref in refs.items():
        for arm, label in zip(ARMS, ("baseline", "full_s5", "aligned_s5")):
            groups.setdefault(label, {})[task] = [_record(task, e, arm) for e in ref["episodes"]]
        parent = Path("rollouts") / f"{root.name}_{task}_sweep"
        for directory in sorted(parent.glob("*")):
            reports = list(directory.glob("*/paired_guidance.json"))
            if not reports:
                continue
            conf = read_json(reports[0])["settings"]
            strength, limit = conf["guidance_strength"], conf.get("guidance_max_steps", 0)
            expected = setting(ref, strength, limit)
            if directory != _directory(parent.name, expected):
                raise ValueError(f"{directory}: inconsistent run name")
            rows = verify(directory, ref, expected, checkpoint)
            number = str(int(strength)) if float(strength).is_integer() else str(strength)
            label = "aligned_s" + number + (f"_h{limit}" if limit else "")
            if task in groups.get(label, {}):
                raise ValueError(f"{task}: duplicate {label}")
            groups.setdefault(label, {})[task] = [_record(task, e, "guided", rows[_key(e)]) for e in ref["episodes"]]

    output = root / "aligned_sweep"
    summary = []
    print("Setting             N   Pick  Place  NoPick  +/-base  +/-s5   XY_L2  Steps  CapHits")
    for label, by_task in groups.items():
        summary.extend(stats(label, t, rows) for t, rows in by_task.items())
        if by_task.keys() != refs.keys():
            print(label, "pending:", ", ".join(sorted(set(refs) - set(by_task))))
            continue
        for scope, chosen in (("validation", [t for t in refs if t != "spatial10"]), ("all", list(refs))):
            if chosen:
                summary.append(stats(label, scope, [r for t in chosen for r in by_task[t]]))
        s = summary[-1]
        xy = "-" if s["xy_median"] is None else f'{s["xy_median"]:.3f}'
        steps = "-" if s["steps_median"] is None else str(s["steps_median"])
        hits = "-" if s["cap_hits"] is None else str(s["cap_hits"])
        print(f"{label:18} {s['n']:2}   {s['pick']:4}   {s['success']:4}    {s['no_pick']:4}   "
              f"{s['wins_vs_baseline']:2}/{s['losses_vs_baseline']:<2}    "
              f"{s['wins_vs_s5']:2}/{s['losses_vs_s5']:<2}   {xy:>5}  {steps:>5}     {hits:>3}")
    output.mkdir(exist_ok=True)
    for name, records in (("summary", summary), ("episodes", [dict(setting=k, **r) for k, group in groups.items()
                                                              for rows in group.values() for r in rows])):
        with (output / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    write_json(output / "summary.json", dict(settings=next(iter(refs.values()))["settings"],
                                             reference=root.name, summary=summary, episodes=groups))
    print("Per-task results and paired episodes:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--strength", type=float, help="Omit to summarize existing runs")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    refs = references(args.reference, args.checkpoint, args.tasks)
    if args.strength is None:
        if args.dry_run or args.max_steps:
            parser.error("--dry-run and --max-steps require --strength")
        summarize(args.reference, refs, args.checkpoint)
    else:
        for task, ref in refs.items():
            run_task(args.reference, task, ref, args.checkpoint, args.strength, args.max_steps, args.dry_run)


if __name__ == "__main__":
    main()
