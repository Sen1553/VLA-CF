"""Compare paired LIBERO-CF runs per task, including the first executed XY chunk.

Usage: python eval/summarize_online_guidance.py rollouts/my_group
Also accepts individual paired_guidance.json files. Keep the two run directories
together with their original names when copying results to another machine.
"""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def trajectories(directory):
    result = {}
    for path in (directory / "trajectories").glob("*.json"):
        traj = read(path)
        log = traj["pick_guidance"]
        key = (log["task_id"], log["init_state_id"])
        if key in result:
            raise ValueError("Duplicate episode in " + str(directory))
        result[key] = (log, traj["sent_prompt"], traj["steps"])
    return result


def first_xy_difference(b, g):
    """Raw action units, not physical displacement or normalized flow velocity."""
    b_log, b_prompt, b_steps = b
    g_log, g_prompt, g_steps = g
    bq, gq = b_log["queries"][0], g_log["queries"][0]
    if (b_prompt != g_prompt or bq["step"] != 0 or gq["step"] != 0
            or bq["guidance_query_key"] != gq["guidance_query_key"]
            or bq["guidance_enabled"] or not gq["guidance_enabled"]):
        raise ValueError("First query prompt, noise key or guidance flags do not match the paired protocol")
    if len(b_steps) < 5 or len(g_steps) < 5:
        return None
    value = math.sqrt(sum((s["action"][k] - t["action"][k]) ** 2
                          for s, t in zip(b_steps[:5], g_steps[:5]) for k in (0, 1)))
    if not math.isfinite(value):
        raise ValueError("Nonfinite first action chunk")
    return value


def check_first_close(log, steps, limit=0):
    """Check the executed trigger, queue flush and latch independently of pick success."""
    if (type(limit) is not int or limit < 0 or limit % 5
            or log.get("guidance_max_steps", 0) != limit):
        raise ValueError("Inconsistent guidance_max_steps")
    stop = next((i for i, step in enumerate(steps) if step["action"][6] > 0), None)
    if log["stop_step"] != stop:
        raise ValueError("Stop step does not match first executed close")
    queries = log["queries"]
    if stop is not None and stop + 1 < len(steps) and not any(q["step"] == stop + 1 for q in queries):
        raise ValueError("Expected immediate replan after first close")
    if limit or "guided_steps" in log:
        # The first close is the only event that can truncate an action chunk.
        end = len(steps) if stop is None else stop + 1
        expected = list(range(0, end, 5)) + list(range(end, len(steps), 5))
        if [q["step"] for q in queries] != expected:
            raise ValueError("Unexpected replan steps for first-close protocol")
        guided = log["arm"] == "guided"
        count = min(end, limit or end) if guided else 0
        reason = "episode_end"
        if not guided:
            reason = "baseline"
        elif stop is not None and count == stop + 1:
            reason = "first_close"
        elif limit and count == limit:
            reason = "max_steps"
        if log.get("guided_steps") != count or log.get("guidance_end_reason") != reason:
            raise ValueError("Incorrect guided steps or guidance end reason")
    for q in queries:
        enabled = (log["arm"] == "guided" and (stop is None or q["step"] <= stop)
                   and (not limit or q["step"] < limit))
        if q["guidance_enabled"] != enabled:
            raise ValueError("Unexpected guidance flag for first-close protocol")


def closing_dy_mm(steps):
    """World Y displacement over the first ten consecutive positive gripper commands."""
    run = 0
    for i, step in enumerate(steps):
        run = run + 1 if step["action"][6] > 0 else 0
        if run == 10:
            # Only post-action measurements are logged. No pre-step pose for step zero.
            if i < 10:
                return None
            return 1000 * (step["eef_pos"][1] - steps[i - 10]["eef_pos"][1])
    return None


def load_pairs(inputs, *, pair_details=None):
    """Optionally retain extra diagnostics from the two validated trajectories."""
    reports = sorted({p for root in inputs for p in (
        [root] if root.is_file() else root.rglob("paired_guidance.json"))})
    if not reports:
        raise ValueError("No paired_guidance.json found")
    rows, seen = [], set()
    settings = None
    excluded = 0
    for path in reports:
        data = read(path)
        if settings is None:
            settings = data["settings"]
        if settings != data["settings"]:
            raise ValueError("Different server settings or checkpoints. Summarize separately: " + str(path))
        suite = read(path.parent / "run_config.json")["args"]["task_suite_name"]
        by_arm = {}
        for arm in ("baseline", "guided"):
            directory = path.parent.parent / Path(data["directories"][arm]).name
            by_arm[arm] = trajectories(directory)
            if len(data["episodes"][arm]) != data["requested"]:
                raise ValueError("Incomplete arm: " + str(path))
        n = 0
        for b, g in zip(data["episodes"]["baseline"], data["episodes"]["guided"]):
            if any(b[k] != g[k] for k in ("task_id", "init_state_id", "split_group_id", "requested_object")):
                raise ValueError("Mismatched episodes in " + str(path))
            if not (b["status"] == g["status"] == "valid"):
                excluded += 1
                continue
            key = (b["task_id"], b["init_state_id"])
            identity = (suite, b["task_id"], b["split_group_id"])
            if identity in seen:
                raise ValueError("Repeated task and initial state. Select one run: " + str(path))
            seen.add(identity)
            n += 1
            pair = []
            for arm, record in (("baseline", b), ("guided", g)):
                traj = by_arm[arm].get(key)
                if not traj or any(traj[0].get(k) != v for k, v in record.items()):
                    raise ValueError("Missing or inconsistent trajectory for {} {} in {}".format(arm, key, path))
                if settings.get("guidance_stop") == "client_first_close_v1":
                    check_first_close(traj[0], traj[2], settings.get("guidance_max_steps", 0))
                pair.append(traj)
            rows.append(dict(suite=suite, task_id=key[0], init_state_id=key[1],
                             target=b["requested_object"], baseline=b["first_pick"], guided=g["first_pick"],
                             baseline_object=b["picked_object"], guided_object=g["picked_object"],
                             baseline_success=b["following_success"], guided_success=g["following_success"],
                             guided_steps=g.get("guided_steps"), guidance_end_reason=g.get("guidance_end_reason"),
                             baseline_close10_dy_mm=closing_dy_mm(pair[0][2]),
                             guided_close10_dy_mm=closing_dy_mm(pair[1][2]),
                             first5_xy_l2=first_xy_difference(*pair), report=str(path)))
            if pair_details is not None:
                rows[-1]["protocol"] = pair_details(*pair)
        if n != data["valid_pairs"]:
            raise ValueError("Incorrect valid pair count in " + str(path))
    if not rows:
        raise ValueError("No jointly valid episodes")
    return rows, excluded, settings


def summarize(rows):
    def rates(key):
        return [mean(r[arm] == key for r in rows) for arm in ("baseline", "guided")]

    def transition(start, end):
        return sum(r["baseline"] == start and r["guided"] == end for r in rows)

    xy = [r["first5_xy_l2"] for r in rows if r["first5_xy_l2"] is not None]
    b, g = rates("correct")
    return dict(pairs=len(rows), pick=(b, g), delta_pp=100*(g-b),
                placement=[mean(r[arm + "_success"] for r in rows) for arm in ("baseline", "guided")],
                wrong_to_correct=transition("wrong", "correct"), correct_to_wrong=transition("correct", "wrong"),
                no_pick=tuple(sum(r[arm] == "no_pick" for r in rows) for arm in ("baseline", "guided")),
                xy_median=median(xy) if xy else None, xy_changed=sum(x > 1e-6 for x in xy), xy_count=len(xy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, help="Optional new CSV of per-initial-state results")
    args = parser.parse_args()
    rows, excluded, settings = load_pairs(args.inputs)
    groups = defaultdict(list)
    for row in rows:
        name = row["suite"].replace("libero_cf_", "") + "{:02d}".format(row["task_id"]+1)
        groups[name].append(row)
    print("Settings:", json.dumps(settings))
    print("Rates in %, baseline -> guided. Excluded pairs:", excluded)
    print("Task         n    Pick (%)     d_pp     Place (%)   W>C C>W  NoPick  XY_changed  XY_median")
    for name, items in sorted(groups.items()) + [("Pooled", rows)]:
        s = summarize(items)
        pick, place = ("{:5.1%}>{:5.1%}".format(*s[k]) for k in ("pick", "placement"))
        xy = "-" if s["xy_median"] is None else "{:.6g}".format(s["xy_median"])
        print("{:<10} {:3d}  {}  {:+6.1f}  {}  {:3d} {:3d}  {:2d}>{:<2d}    {:3d}/{:<3d}    {}".format(
            name, len(items), pick, s["delta_pp"], place, s["wrong_to_correct"], s["correct_to_wrong"],
            *s["no_pick"], s["xy_changed"], s["xy_count"], xy))
    print("Task-mean first pick delta: {:+.2f} pp".format(mean(summarize(v)["delta_pp"] for v in groups.values())))
    print("XY_changed: first 5 executed XY commands differ by L2 > 1e-6. XY_median is in raw command units.")
    closing = [(r["baseline_close10_dy_mm"], r["guided_close10_dy_mm"]) for r in rows
               if r["baseline_close10_dy_mm"] is not None and r["guided_close10_dy_mm"] is not None]
    if closing:
        b, g = zip(*closing)
        print("First 10 consecutive close commands | paired={}/{} | median world dY (mm): {:+.2f} -> {:+.2f}"
              .format(len(closing), len(rows), median(b), median(g)))
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
