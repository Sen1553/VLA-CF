"""Episode-balanced phases on the recorded S7 paths, using local Oracle references."""

from collections import defaultdict
import math

from eval import train6_direction_metrics as metrics
from eval.cf19_metrics import _write_csv
from pick_scorer.common import read_json, write_json


PHASES = ("0_15", "15_30", "30_close")
FULL_FIELDS = ("grad_cos", "flow_cos", "delta_cos", "grad_gap", "off_progress_mm",
               "on_progress_mm", "gain_mm", "relative_gain_mm", "on_margin_mm")


def _check_episode(episode, queries):
    """A closing action counts toward the last query even for a short prefix."""
    queries.sort(key=lambda x: x["step"])
    end = 0
    for i, row in enumerate(queries):
        last = i == len(queries) - 1
        if (row["model"] not in ("aligned", "C_last") or row["arm"] != row["model"] + "_s7_h0"
                or row["target"] != episode["target"] or row["step"] != i * 5
                or row["last_query"] != last or not 1 <= row["common_steps"] <= row["logged_steps"] <= 5
                or (not last and row["logged_steps"] != 5)):
            raise ValueError("Expected all S7 queries on the scoring model's own path")
        for key in ("oracle_grad_cos", "oracle_flow_cos"):
            value = row[key]
            if value is not None and (not math.isfinite(value) or abs(value) > 1):
                raise ValueError("Invalid " + key)
        end = row["step"] + row["logged_steps"]
    if not end or (episode["close_step"] is not None and end != episode["close_step"] + 1):
        raise ValueError("Incomplete S7 episode up to first close")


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
    if plan.get("strength") != 7 or plan.get("starts") is not None:
        raise ValueError("Expected an all-query S7 plan")
    def identity(row):
        return row["task"], row["arm"], row["init"]

    streams = defaultdict(list)
    for row in rows:
        streams[identity(row)].append(row)
    if len(streams) != len(episodes) or set(streams) != {identity(e) for e in episodes}:
        raise ValueError("Missing or duplicate S7 trajectories")
    groups = defaultdict(list)
    for episode in episodes:
        queries = streams[identity(episode)]
        _check_episode(episode, queries)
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
    print("S7 | episode means | C and flow vs local Oracle | delta and mm on full 5-step pairs")
    print("Task       Model    Phase      Eps  C/N    FlowN Full5      C    flow   delta   gain   rel.   move")
    for p in phases:
        fields = ("oracle_grad_cos", "oracle_flow_cos", "delta_cos", "gain_mm",
                  "relative_gain_mm", "on_progress_mm")
        values = " ".join(f"{p[k]:+6.3f}" if p[k] is not None else "   n/a" for k in fields)
        print(f"{p['task']:10} {p['model']:8} {p['phase']:9} {p['episodes']:3} "
              f"{p['oracle_grad_n']:3}/{p['n']:<3} {p['oracle_flow_n']:5} {p['full5']:5} {values}")
    print("Phases:", folder / "by_phase.csv", flush=True)
