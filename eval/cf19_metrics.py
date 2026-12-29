"""Paired CF19 evaluation. Rates are fractions, paired differences are percentage points."""

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean, median


IDENTITY = ("scene", "group", "observation", "key", "prompt", "target", "status")
OUTCOMES = ("correct", "wrong", "no_pick", "ambiguous")
RATES = ("pick", "wrong", "no_pick", "ambiguous", "success", "touch", "guided_steps")
SWAPS = (("spatial04", "spatial12"), ("spatial06", "spatial14"), ("spatial10", "spatial15"))


def _paired(rows):
    arms, task_info = defaultdict(dict), {}
    for r in rows:
        arm, task, init = r["arm"], r["task"], r["init"]
        key = (task, init)
        if key in arms[arm]:
            raise ValueError(f"Duplicate {arm} episode {key}")
        if type(init) is not int or not 0 <= init < 50:
            raise ValueError(f"Invalid initial state index {key}")
        if r["status"] == "valid":
            if (r["pick"] not in OUTCOMES or type(r["success"]) is not bool
                    or (r["touch"] is not None and type(r["touch"]) is not bool)
                    or not r["observation"] or type(r["key"]) is not int):
                raise ValueError(f"Incomplete valid episode {arm} {key}")
        elif r["status"] != "invalid_initial":
            raise ValueError(f"Unscored episode {arm} {key}: {r['status']}")
        info = (r["scene"], r["prompt"], r["target"])
        if not all(info) or not r["group"] or task_info.setdefault(task, info) != info:
            raise ValueError(f"Inconsistent task identity {arm} {key}")
        arms[arm][key] = r
    if not arms.get("baseline"):
        raise ValueError("A baseline is required")
    base = arms["baseline"]
    for arm, values in arms.items():
        if values.keys() != base.keys():
            raise ValueError(f"Different episode sets for {arm}: {sorted(values.keys() ^ base.keys())[:5]}")
        for k, r in values.items():
            mismatch = [field for field in IDENTITY if r[field] != base[k][field]]
            if mismatch:
                raise ValueError(f"Unpaired {arm} {k}: {mismatch}")
    return {arm: arms[arm] for arm in sorted(arms, key=lambda x: (x != "baseline", x))}


def _rates(rows):
    valid = [r for r in rows if r["status"] == "valid"]
    if not valid:
        raise ValueError(f"No valid initial states in {rows[0]['task']}")
    touches = [r["touch"] for r in valid if r["touch"] is not None]
    counts = Counter(r["pick"] for r in valid)
    return dict(n=len(valid), invalid_initial=len(rows)-len(valid), touch_n=len(touches),
                pick=counts["correct"]/len(valid), wrong=counts["wrong"]/len(valid),
                no_pick=counts["no_pick"]/len(valid), ambiguous=counts["ambiguous"]/len(valid),
                success=mean(r["success"] for r in valid), touch=mean(touches) if touches else None,
                guided_steps=mean(r["guided_steps"] for r in valid))


def _macro(groups):
    # Counts are additive. Each input group, regardless of its size, has one vote per rate.
    result = {}
    for arm in groups[0]:
        entries = [g[arm] for g in groups]
        out = {k: sum(x[k] for x in entries) for k in ("n", "invalid_initial", "touch_n")}
        for k in RATES:
            observed = [x[k] for x in entries if x[k] is not None]
            out[k] = mean(observed) if observed else None
        result[arm] = out
    return result


def _scenes(tasks, scenes):
    buckets = defaultdict(list)
    for task, table in tasks.items():
        buckets[scenes[task]].append(table)
    return {scene: _macro(buckets[scene]) for scene in sorted(buckets)}


def _interval(diffs):
    """Percentile bootstrap over paired source scenes, preserving every variant and reset."""
    rng = random.Random(7)
    estimates = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10000))
    return [estimates[249], estimates[9749]]


def _compare(arms, before, after, by_scene, bootstrap):
    pairs = [(x, arms[after][k]) for k, x in arms[before].items() if x["status"] == "valid"]
    counts = Counter(x["pick"] + "_to_" + y["pick"] for x, y in pairs)
    result = dict(n=len(pairs), transitions=dict(counts), wrong_to_correct=counts["wrong_to_correct"],
                  correct_to_wrong=counts["correct_to_wrong"],
                  gains=sum(x["pick"] != "correct" and y["pick"] == "correct" for x, y in pairs),
                  losses=sum(x["pick"] == "correct" and y["pick"] != "correct" for x, y in pairs))
    for field in ("pick", "success", "no_pick"):
        diffs = [100 * (s[after][field] - s[before][field]) for s in by_scene.values()]
        result[field + "_delta_pp"] = mean(diffs)
        if bootstrap:
            result[field + "_ci95_pp"] = _interval(diffs)
    xy = [math.sqrt(sum((a[i] - b[i]) ** 2 for a, b in zip(x["first_xy"], y["first_xy"]) for i in (0, 1)))
          for x, y in pairs if len(x["first_xy"]) == len(y["first_xy"]) == 5]
    result.update(xy_n=len(xy), xy_changed=sum(d > 1e-6 for d in xy), xy_median=median(xy) if xy else None)
    return result


def _swaps(arms):
    """Use only physically paired Spatial episodes with two different goals."""
    base = arms["baseline"]
    results = {}
    for a, b in SWAPS:
        indices = [{i for task, i in base if task == t} for t in (a, b)]
        if not all(indices):
            continue
        valid, excluded = [], {}
        for i in sorted(indices[0] | indices[1]):
            x, y = base.get((a, i)), base.get((b, i))
            if not x or not y:
                reasons = ["missing"]
            elif x["status"] != "valid" or y["status"] != "valid":
                reasons = ["invalid_initial"]
            else:
                reasons = [k for k in ("scene", "group", "observation", "key") if x[k] != y[k]]
                if x["prompt"] == y["prompt"] or x["target"] == y["target"]:
                    reasons.append("same_prompt_or_target")
            if reasons:
                excluded[str(i)] = reasons
            else:
                valid.append(i)
        scores = {}
        for name, table in arms.items():
            both = sum(all(table[t, i]["pick"] == "correct" for t in (a, b)) for i in valid)
            scores[name] = dict(both_correct=both, rate=both/len(valid) if valid else None)
        results[a + "_" + b] = dict(n=len(valid), excluded=excluded, arms=scores)
    return results


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, output_dir):
    """Check paired episodes before writing any results. The caller checks the planned task list."""
    arms = _paired(rows)
    base = arms["baseline"]
    tasks = sorted({t for t, _ in base})
    scenes = {t: r["scene"] for (t, _), r in base.items()}
    by_task = {t: {arm: _rates([table[k] for k in base if k[0] == t]) for arm, table in arms.items()}
               for t in tasks}
    by_scene = _scenes(by_task, scenes)
    overall = _macro(list(by_scene.values()))
    task_macro = _macro(list(by_task.values()))
    pooled = {arm: _rates(list(table.values())) for arm, table in arms.items()}
    by_suite = {}
    for suite in sorted({t.rstrip("0123456789") for t in tasks}):
        items = {t: by_task[t] for t in tasks if t.startswith(suite)}
        by_suite[suite] = _macro(list(_scenes(items, scenes).values()))
    bootstrap = len(tasks) == 16 and len(by_scene) == 8
    pairs = [("baseline", name) for name in arms if name != "baseline"]
    for name in arms:
        if name == "full" or name.startswith("full_"):
            other = "aligned" + name[4:]
            if other in arms:
                pairs.append((name, other))
    comparisons = {a + "_to_" + b: _compare(arms, a, b, by_scene, bootstrap) for a, b in pairs}
    swaps = _swaps(arms)
    summary = dict(aggregation="equal tasks within source scene, then equal source scenes",
                   requested=len(base), invalid_initial=overall["baseline"]["invalid_initial"],
                   overall=overall, task_macro=task_macro, pooled=pooled,
                   by_task=by_task, by_scene=by_scene, by_suite=by_suite,
                   comparisons=comparisons, instruction_swaps=swaps,
                   bootstrap=(dict(unit="source_scene", n=len(by_scene), draws=10000,
                                   method="paired percentile", seed=7) if bootstrap else None))
    raw = json.dumps(summary, allow_nan=False, indent=2, ensure_ascii=False)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "episodes.csv", [dict(table[k], first_xy=json.dumps(table[k]["first_xy"], allow_nan=False))
                                      for table in arms.values() for k in sorted(base)])
    for kind, results in (("task", by_task), ("suite", by_suite)):
        _write_csv(out / ("by_" + kind + ".csv"),
                   [{kind: key, "arm": arm, **r} for key, table in results.items() for arm, r in table.items()])
    (out / "summary.json").write_text(raw + "\n", encoding="utf-8")
    print("Source-scene macro | tasks={} scenes={} invalid={}/{} per arm".format(
        len(tasks), len(by_scene), summary["invalid_initial"], len(base)))
    print("Arm                         N    Pick   Success NoPick  Pick vs base   Gains/Losses  Task-mean pick")
    for arm, r in overall.items():
        c = comparisons.get("baseline_to_" + arm)
        delta = "{pick_delta_pp:+7.2f} pp     {gains}/{losses}".format(**c) if c else "      -            -"
        print(f"{arm:25} {r['n']:4} {r['pick']:7.2%} {r['success']:7.2%} {r['no_pick']:7.2%}  {delta}"
              f"    {task_macro[arm]['pick']:.2%}")
    for pair, results in swaps.items():
        print(pair, "matched:", results["n"], "excluded:", len(results["excluded"]), "both correct:",
              {arm: s["both_correct"] for arm, s in results["arms"].items()})
    return summary
