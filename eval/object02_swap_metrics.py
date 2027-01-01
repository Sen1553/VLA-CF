"""Object02 paired XY gradients under a physical Butter/Tomato Sauce swap."""

from collections import Counter

import numpy as np

from eval.cf19_metrics import _write_csv
from eval.object02_gradient_metrics import NAMES, TIE, _cos, _fmt, _mean, _unit
from pick_scorer.common import write_json


def _index(cases, plan):
    groups, windows, skipped = {}, {}, {}
    for case in cases:
        init, group = case["init"], case["group"]
        if not group or group in groups.values() or init in groups:
            raise ValueError(f"Duplicate or missing group at init={init}")
        groups[init] = group
        for w in case["windows"]:
            key = init, w["step"]
            if w["init"] != init or key in windows or set(w["models"]) != set(plan["models"]):
                raise ValueError(f"Duplicate or mismatched window {key}")
            windows[key] = w
        for omit in case["skipped"]:
            key = init, omit["step"]
            if key in windows or key in skipped or not omit.get("reason"):
                raise ValueError(f"Unexplained or duplicate skip {key}")
            skipped[key] = omit["reason"]
    if (windows.keys() | skipped.keys()) != {(i, t) for i in groups for t in plan["starts"]}:
        raise ValueError("Every requested window must be measured or explicitly skipped")
    return groups, windows, skipped


def _array(value, shape):
    value = np.asarray(value, float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite values with shape {shape}")
    return value


def _references(a, b, matrix, atol):
    for key, shape, tol in (("actions", (5, 7), 0), ("start_eef", (3,), atol), ("endpoint", (3,), atol)):
        if not np.allclose(_array(a[key], shape), _array(b[key], shape), atol=tol, rtol=0):
            raise ValueError(f"Unpaired {key} at init={a['init']} step={a['step']}")
    before, after = [_array(w["goals"], (3, 3)) for w in (a, b)]
    expected = before.copy()
    expected[[0, 2], :2] = before[[2, 0], :2]
    if (np.linalg.norm(before[0, :2] - before[2, :2]) <= 2 * atol
            or not np.allclose(expected, after, atol=atol, rtol=0)):
        raise ValueError(f"Inconsistent XY swap at init={a['init']} step={a['step']}")
    return [[_unit(matrix.T @ offset) for offset in goals[:, :2] - np.asarray(w["endpoint"])[:2]]
            for goals, w in ((before, a), (after, b))]


def _measure(a, b, refs, model):
    gradients = [_array(w["models"][model]["gradients"], (3, 5, 2)).reshape(3, 10) for w in (a, b)]
    for i, name in enumerate(NAMES):
        moved = i != 1
        old, new = refs[0][i], refs[1][i]
        pre, post = (_unit(g[i]) for g in gradients)
        valid = all(v is not None for v in (old, new, pre, post))
        # Hold both reference vectors fixed when comparing the old and new
        # gradients. A stationary gradient earns zero new_gain even if a
        # previously incorrect site becomes correct after the swap.
        v00, v01 = _cos(pre, old), _cos(pre, new)
        v10, v11 = _cos(post, old), _cos(post, new)
        both = same = gain = None
        if moved:
            both = valid and v00 > 0 and v00 - v01 > TIE and v11 > 0 and v11 - v10 > TIE
            same = valid and ((v00 - v01 > TIE and v10 - v11 > TIE)
                              or (v01 - v00 > TIE and v11 - v10 > TIE))
            gain = v11 - v01 if valid else None
        yield dict(init=a["init"], step=a["step"], model=model, prompt=name, moved=moved,
                   valid=valid, zero_gradient=pre is None or post is None, pre_own_cos=v00, post_own_cos=v11,
                   pre_new_cos=v01, post_old_cos=v10, grad_cos=_cos(pre, post), reference_cos=_cos(old, new),
                   new_gain=gain, both_win=both, same_site=same)


def _aggregate(rows):
    prompts = {}
    for name in NAMES:
        sample = [r for r in rows if r["prompt"] == name]
        valid = [r for r in sample if r["valid"]]
        paired = {k: _mean(valid, k) for k in ("pre_own_cos", "post_own_cos", "pre_new_cos", "post_old_cos",
                                               "grad_cos", "reference_cos", "new_gain")}
        prompts[name] = dict(paired, valid=len(valid), zero_gradient=sum(r["zero_gradient"] for r in sample),
                             both_win_rate=_mean(sample, "both_win"), same_site_rate=_mean(sample, "same_site"))
    return dict(windows=len(rows) // len(NAMES), states=len({r["init"] for r in rows}), prompts=prompts)


def _pct(x):
    return "     -" if x is None else f"{x:6.1%}"


def report(folder, plan, original_cases, swapped_cases):
    """Summarize identical queries across layouts. Callers verify both plans and cache hashes."""
    ids = [n + "_1" for n in NAMES]
    prompts = ["pick up the " + n.replace("_", " ") + " and place it in the basket" for n in NAMES]
    atol = plan["atol"]
    matrix = _array(plan["matrix"], (2, 10))
    if plan["prompts"] != prompts or plan["object_ids"] != ids or not np.isfinite(atol) or atol < 0:
        raise ValueError("Expected Object02 prompt and object order and finite replay tolerance")
    groups, original, omitted = _index(original_cases, plan)
    other_groups, swapped, skipped = _index(swapped_cases, plan)
    if groups != other_groups or not swapped.keys() <= original.keys():
        raise ValueError("Unpaired initial states or swapped windows")
    if not swapped:
        raise ValueError(f"No paired windows. Skips {dict(Counter(skipped.values()))}")
    excluded = [dict(init=i, step=t, reason=why, source="baseline" if (i, t) in omitted else "swap")
                for (i, t), why in sorted({**skipped, **omitted}.items())]
    rows = []
    for key in sorted(swapped):
        a, b = original[key], swapped[key]
        refs = _references(a, b, matrix, atol)
        for model in plan["models"]:
            rows.extend(_measure(a, b, refs, model))
    result = dict(plan=plan, episodes=len(groups), original_windows=len(original), windows=len(swapped),
                  skipped=excluded, models={})
    print(f"Object02 XY swap | paired {len(swapped)}/{len(original)} baseline windows | "
          f"skips {dict(Counter(r['reason'] for r in excluded))}")
    print("Model    Step  Prompt          Valid/N    Own pre/post    Grad/Ref cos   NewGain   Both  SameSite")
    for model in plan["models"]:
        subset = [r for r in rows if r["model"] == model]
        overall = _aggregate(subset)
        steps = {str(t): _aggregate([r for r in subset if r["step"] == t]) for t in plan["starts"]}
        result["models"][model] = dict(overall=overall, by_step=steps)
        for phase, block in [("all", overall), *steps.items()]:
            names = ("butter", "tomato_sauce", "cream_cheese") if phase == "all" else ("butter",)
            for name in names:
                row = block["prompts"][name]
                print(f'{model:8} {phase:>4}  {name:13} {row["valid"]:4}/{block["windows"]:<3}  '
                      f'{_fmt(row["pre_own_cos"])}/{_fmt(row["post_own_cos"])}  '
                      f'{_fmt(row["grad_cos"])}/{_fmt(row["reference_cos"])}  {_fmt(row["new_gain"])}  '
                      f'{_pct(row["both_win_rate"])}  {_pct(row["same_site_rate"])}')
    folder.mkdir(parents=True, exist_ok=True)
    _write_csv(folder / "paired.csv", rows)
    write_json(folder / "summary.json", result)
    print("Saved:", folder / "summary.json")
    return result
