"""Compare episode-balanced Train6 S3/S5/S7 phases using local Oracle references."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

from eval import train6_direction_metrics as metrics
from eval.cf19_metrics import _write_csv
from eval.cf19_train_probe import COUNT, STARTS
from eval.train6_oracle_client import STRENGTHS, TASKS
from pick_scorer.common import read_json, write_json


MODELS = ("aligned", "C_last")
PHASES = ("0_15", "15_30", "30_close")
FULL_FIELDS = ("grad_cos", "flow_cos", "delta_cos", "grad_gap", "off_progress_mm",
               "on_progress_mm", "gain_mm", "relative_gain_mm", "on_margin_mm")


def _check_episode(episode, queries, strength):
    """A closing action counts toward the last query even for a short prefix."""
    queries.sort(key=lambda x: x["step"])
    end = 0
    for i, row in enumerate(queries):
        last = i == len(queries) - 1
        if (row["model"] not in MODELS or row["arm"] != row["model"] + f"_s{strength}_h0"
                or row["target"] != episode["target"] or row["step"] != i * 5
                or row["last_query"] != last or not 1 <= row["common_steps"] <= row["logged_steps"] <= 5
                or (not last and row["logged_steps"] != 5)):
            raise ValueError(f"Expected all S{strength} queries on the scoring model's own path")
        for key in ("oracle_grad_cos", "oracle_flow_cos"):
            value = row[key]
            if value is not None and (not math.isfinite(value) or abs(value) > 1):
                raise ValueError("Invalid " + key)
        end = row["step"] + row["logged_steps"]
    if not end or (episode["close_step"] is not None and end != episode["close_step"] + 1):
        raise ValueError(f"Incomplete S{strength} episode up to first close")


def _summarize(group, phase):
    # Each episode contributes at most one mean per field, even if one runs to timeout.
    per_episode = []
    n = full5 = full5_episodes = 0
    counts = {"oracle_grad": 0, "oracle_flow": 0}
    for queries in group:
        selected = [r for r in queries if min(2, r["step"] // 15) == phase]
        if not selected:
            continue
        n += len(selected)
        full = [r for r in selected if r["common_steps"] == 5]
        full5 += len(full)
        full5_episodes += bool(full)
        values = {key: metrics.mean(r[key] for r in full) for key in FULL_FIELDS}
        # A full OFF lookahead can define the reference even when ON stopped early.
        for prefix in counts:
            key = prefix + "_cos"
            counts[prefix] += sum(r[key] is not None for r in selected)
            values[key] = metrics.mean(r[key] for r in selected)
        per_episode.append(values)
    summary = dict(phase=PHASES[phase], total_episodes=len(group), episodes=len(per_episode),
                   n=n, full5=full5, partial=n-full5, full5_episodes=full5_episodes)
    for prefix, count in counts.items():
        summary[prefix + "_n"] = count
        summary[prefix + "_episodes"] = sum(v[prefix + "_cos"] is not None for v in per_episode)
    for key in ("oracle_grad_cos", "oracle_flow_cos") + FULL_FIELDS:
        summary[key] = metrics.mean(v[key] for v in per_episode)
    return summary


def by_phase(plan, rows, episodes):
    if plan.get("strength") not in STRENGTHS or plan.get("starts", False) is not None:
        raise ValueError("Expected an all-query Train6 S3, S5 or S7 plan")

    def identity(row):
        return row["task"], row["arm"], row["init"]

    streams = defaultdict(list)
    for row in rows:
        streams[identity(row)].append(row)
    if len(streams) != len(episodes) or set(streams) != {identity(e) for e in episodes}:
        raise ValueError("Missing or duplicate Train6 trajectories")
    groups = defaultdict(list)
    for episode in episodes:
        queries = streams[identity(episode)]
        _check_episode(episode, queries, plan["strength"])
        groups[episode["task"], episode["arm"], queries[0]["model"]].append(queries)
    return [dict(task=t, arm=arm, model=m, **_summarize(group, phase))
            for (t, arm, m), group in sorted(groups.items()) for phase in range(len(PHASES))]


def report(folder, plan, rows, paths, episodes):
    phases = by_phase(plan, rows, episodes)
    metrics.report(folder, plan, rows, paths, episodes)
    _write_csv(folder / "by_phase.csv", phases)
    path = folder / "summary.json"
    summary = read_json(path)
    summary.update(by_phase=phases, phase_aggregation=(
        "Equal weight per episode with valid values. Query start in [0,15), [15,30), "
        "[30,first close or end). Oracle cosines use complete local OFF lookahead. "
        "Other phase metrics require five common executed steps."))
    write_json(path, summary)
    print(f"S{plan['strength']} | episode means | C and flow vs local Oracle | delta and mm on full 5-step pairs")
    print("Task       Model    Phase      Eps  C/N    FlowN Full5      C    flow   delta   gain   rel.   move")
    for p in phases:
        fields = ("oracle_grad_cos", "oracle_flow_cos", "delta_cos", "gain_mm",
                  "relative_gain_mm", "on_progress_mm")
        values = " ".join(f"{p[k]:+6.3f}" if p[k] is not None else "   n/a" for k in fields)
        print(f"{p['task']:10} {p['model']:8} {p['phase']:9} {p['episodes']:3} "
              f"{p['oracle_grad_n']:3}/{p['n']:<3} {p['oracle_flow_n']:5} {p['full5']:5} {values}")
    print("Phases:", folder / "by_phase.csv", flush=True)


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _validated_phases(folder, report_data, strength, n):
    """Recompute phases to catch stale summary files or mismatched episode prefixes."""
    episodes = _csv(folder / "episodes.csv")
    expected = {(t, f"{m}_s{strength}_h0", STARTS[t] + i)
                for t in TASKS for m in MODELS for i in range(n)}
    for e in episodes:
        e["init"] = int(e["init"])
        e["close_step"] = int(e["close_step"]) if e["close_step"] else None
    if (len(episodes) != len(expected) or report_data["trajectories"] != len(expected)
            or {(e["task"], e["arm"], e["init"]) for e in episodes} != expected):
        raise ValueError(f"Unexpected training resets in {folder}")
    windows = _csv(folder / "windows.csv")
    for w in windows:
        for k in ("init", "step", "logged_steps", "common_steps"):
            w[k] = int(w[k])
        if w["last_query"] not in ("True", "False"):
            raise ValueError(f"Invalid last_query in {folder}")
        w["last_query"] = w["last_query"] == "True"
        for k in ("oracle_grad_cos", "oracle_flow_cos") + FULL_FIELDS:
            w[k] = float(w[k]) if w[k] else None
    phases = by_phase(report_data["plan"], windows, episodes)
    if report_data["paired_queries"] != len(windows) or report_data["by_phase"] != phases:
        raise ValueError(f"Stale phase summary in {folder}")
    return phases


def collect(root, n=COUNT):
    """Match resets and settings. Episode lengths may differ after guidance."""
    if not 1 <= n <= COUNT:
        raise ValueError("Expected n=1..5")
    phases, inputs = [], {}
    for s in STRENGTHS:
        schema = f"train6_direction_s{s}_xy_v1"
        folder = root / schema / "reports" / f"n{n:02d}"
        data = read_json(folder / "summary.json")
        plan = data["plan"]
        if (plan.get("schema") != schema or plan.get("strength") != s or plan.get("seed") != 7
                or plan.get("trace") is not True or set(plan.get("models", {})) != set(MODELS)
                or not all(k in plan for k in ("source", "pi", "calibration", "jacobian_sha", "matrix"))
                or (s != 3 and not plan.get("sweep"))):
            raise ValueError(f"Invalid S{s} plan in {folder}")
        shared = {k: v for k, v in plan.items() if k not in ("strength", "schema", "sweep")}
        if s == 3:
            reference = shared
        elif shared != reference or (s == 7 and plan["sweep"] != inputs["s5"]["plan"]["sweep"]):
            raise ValueError(f"Mismatched checkpoints, settings or source in {folder}")
        rows = _validated_phases(folder, data, s, n)
        phases.extend(dict(strength=s, **p) for p in rows)
        inputs[f"s{s}"] = {k: data[k] for k in ("plan", "trajectories", "paired_queries", "max_action_error")}
    phases.sort(key=lambda p: (p["task"], p["model"], p["strength"], PHASES.index(p["phase"])))
    dest = root / "train6_direction_strengths_xy_v1" / "reports" / f"n{n:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    _write_csv(dest / "by_phase.csv", phases)
    result = dict(split="train", n_per_task=n, inputs=inputs, by_phase=phases,
                  phase_aggregation=data["phase_aggregation"])
    write_json(dest / "summary.json", result)
    print("Train6 | local Oracle flow cosine (episodes) | [0,15)   [15,30)   30 to close")
    for i in range(0, len(phases), len(PHASES)):
        p = phases[i]
        values = [f"{r['oracle_flow_cos']:+.3f} ({r['oracle_flow_episodes']})"
                  if r["oracle_flow_cos"] is not None else "   n/a (0)"
                  for r in phases[i:i+len(PHASES)]]
        print(f"{p['task']:10} {p['model']:8} S{p['strength']}  " + "  ".join(values))
    print("Combined phases:", dest / "by_phase.csv")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, choices=range(1, COUNT+1), default=COUNT)
    args = parser.parse_args()
    collect(args.work_dir, args.n)
