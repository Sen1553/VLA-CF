"""Paired instruction diagnostics on identical recorded actions, in raw XY units."""

from itertools import combinations

import numpy as np

from eval.cf19_metrics import _write_csv
from pick_scorer.common import write_json


NAMES = ("butter", "cream_cheese", "tomato_sauce")
EPS = 1e-12
TIE = 1e-6


def _unit(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > EPS else None


def _cos(a, b):
    return None if a is None or b is None else float(np.clip(a @ b, -1, 1))


def measure(matrix, window, model, names=NAMES):
    """Compare every prompt to every object, without using scores to infer direction."""
    output = window["models"][model]
    scores, gradients = [np.asarray(output[k], float) for k in ("scores", "gradients")]
    goals, endpoint = [np.asarray(window[k], float) for k in ("goals", "endpoint")]
    if (scores.shape != (3,) or gradients.shape != (3, 5, 2) or goals.shape != (3, 3)
            or endpoint.shape != (3,) or matrix.shape != (2, 10)
            or not all(np.isfinite(x).all() for x in (matrix, scores, gradients, goals, endpoint))):
        raise ValueError("Invalid prompt output, geometry or XY response matrix")
    g = [_unit(v.flatten()) for v in gradients]
    # Same reference as build_gradient_labels._direction with min_distance_mm=0.
    u = [_unit(offset) for offset in goals[:, :2] - endpoint[:2]]
    d = [None if v is None else _unit(matrix.T @ v) for v in u]
    cos = [[_cos(grad, ref) for ref in d] for grad in g]
    key = dict(init=window["init"], step=window["step"], model=model)
    prompts, swaps = [], []
    for i, name in enumerate(names):
        own = cos[i][i]
        gap, winner = None, "undefined"
        if None not in cos[i]:
            gap = own - max(c for j, c in enumerate(cos[i]) if i != j)
            best = sorted(cos[i], reverse=True)
            winner = "tie" if best[0] - best[1] <= TIE else names[int(np.argmax(cos[i]))]
        row = dict(key, prompt=name, score=float(scores[i]), grad_norm=float(np.linalg.norm(gradients[i])),
                   own_cos=own, gap=gap, winner=winner,
                   own_win=gap is not None and gap > TIE and own > 0)
        row.update({"cos_" + target: value for target, value in zip(names, cos[i])})
        prompts.append(row)
    for i, j in combinations(range(3), 2):
        # Requiring a positive own projection prevents "less wrong" counting as success.
        both = all(cos[a][b] is not None and cos[a][a] is not None
                   and cos[a][a] > 0 and cos[a][a] - cos[a][b] > TIE for a, b in ((i, j), (j, i)))
        swaps.append(dict(key, pair=names[i] + "/" + names[j], grad_cos=_cos(g[i], g[j]),
                          reference_cos=_cos(d[i], d[j]), both_win=both))
    return prompts, swaps


def _mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def _aggregate(prompts, swaps, names=NAMES):
    result = dict(windows=len(prompts) // 3, states=len({r["init"] for r in prompts}), prompts={}, swaps={})
    for name in names:
        rows = [r for r in prompts if r["prompt"] == name]
        result["prompts"][name] = dict(
            cos={n: _mean(rows, "cos_" + n) for n in names}, own_cos=_mean(rows, "own_cos"),
            mean_gap=_mean(rows, "gap"), own_win_rate=_mean(rows, "own_win"),
            zero_gradient=sum(r["grad_norm"] <= EPS for r in rows),
            winners={n: sum(r["winner"] == n for r in rows) for n in (*names, "tie", "undefined")})
    for name in sorted({r["pair"] for r in swaps}):
        rows = [r for r in swaps if r["pair"] == name]
        result["swaps"][name] = dict(grad_cos=_mean(rows, "grad_cos"), reference_cos=_mean(rows, "reference_cos"),
                                     both_win_rate=_mean(rows, "both_win"),
                                     valid=sum(None not in (r["grad_cos"], r["reference_cos"]) for r in rows))
    return result


def _fmt(x):
    return "   n/a" if x is None else f"{x:+.3f}"


def report(folder, plan, cases, names=NAMES):
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError("Three distinct prompt labels required")
    matrix = np.asarray(plan["matrix"], float)
    windows = [w for c in cases for w in c["windows"]]
    if not windows:
        raise ValueError("No eligible pre-close windows. Check skips in the prepared cases.")
    prompts, swaps = [], []
    result = dict(plan=plan, episodes=len(cases), windows=len(windows), skipped=[
        dict(init=c["init"], **r) for c in cases for r in c["skipped"]], models={})
    print(f'{plan.get("name", "Object02")} baseline | {len(cases)} episodes | {len(windows)} windows | skipped {len(result["skipped"])}')
    for model in plan["models"]:
        p, s = [], []
        for window in windows:
            rows, pairs = measure(matrix, window, model, names)
            p.extend(rows)
            s.extend(pairs)
        overall = _aggregate(p, s, names)
        by_step = {}
        for step in plan["starts"]:
            by_step[str(step)] = _aggregate([r for r in p if r["step"] == step], [r for r in s if r["step"] == step], names)
        result["models"][model] = dict(overall=overall, by_step=by_step)
        width = max(13, max(map(len, names)))
        print(f"{model} | prompt".ljust(width + 1), " ".join(n.rjust(width) for n in names), "   gap    own_win  zeros")
        for name, row in overall["prompts"].items():
            values = " ".join(_fmt(row["cos"][n]).rjust(width) for n in names)
            print(f' {name:{width}} {values}  {_fmt(row["mean_gap"])}   {row["own_win_rate"]:6.1%}   {row["zero_gradient"]}')
        for pair, row in overall["swaps"].items():
            print(f'  {pair:26} grad_cos={_fmt(row["grad_cos"])} ref_cos={_fmt(row["reference_cos"])}'
                  f' both_win={row["both_win_rate"]:.1%}')
        for step, block in by_step.items():
            row = block["prompts"][names[0]]
            print(f'  t={step:>2} n={block["windows"]:2} {names[0]} own_cos={_fmt(row["own_cos"])}'
                  f' gap={_fmt(row["mean_gap"])} winners={row["winners"]}')
        prompts.extend(p)
        swaps.extend(s)
    folder.mkdir(parents=True, exist_ok=True)
    _write_csv(folder / "per_prompt.csv", prompts)
    _write_csv(folder / "swaps.csv", swaps)
    write_json(folder / "summary.json", result)
    print("Saved:", folder / "summary.json")
    return result
