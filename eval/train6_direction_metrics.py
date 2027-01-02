"""Separate local, same-query interventions from distances on the original closed-loop paths."""

from collections import defaultdict

import numpy as np

from eval.cf19_metrics import _write_csv
from pick_scorer.common import write_json


def _array(x, shape):
    value = np.asarray(x, float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {shape}, got {value.shape}")
    return value


def _cos(a, b):
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return None if scale < 1e-12 else float(np.clip(np.dot(a, b) / scale, -1., 1.))


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def oracle_alignment(matrix, window, scores, lookahead):
    """Use the same frozen target and local five-step OFF endpoint as the online Oracle."""
    from eval.train6_oracle_client import direction

    row = dict(oracle_lookahead_steps=len(lookahead)-1, oracle_grad_cos=None, oracle_flow_cos=None)
    if len(lookahead) != 6:
        return row
    goal = _array(window["goals"][0], (3,))[:2]
    endpoint = _array(lookahead[-1]["eef"], (3,))[:2]
    ref = direction(matrix, goal, endpoint).ravel().astype(float)
    row["oracle_grad_cos"] = _cos(_array(scores["gradient"], (5, 2)).ravel(), ref)
    if "flow_gradients" in scores:
        flow = _array(scores["flow_gradients"], (5, 5, 2))
        row["oracle_flow_cos"] = mean(_cos(g.ravel(), ref) for g in flow)
    return row


def measure(names, matrix, window, scores, branches):
    """Index 0 is the requested object. Freeze all sites at the shared query time.

    Compare the same number of executed steps on the two branches. A partial
    chunk has no 5-step Jacobian label and is never included in its cosine.
    """
    goals = _array(window["goals"], (len(names), 3))
    start = _array(window["start_eef"], (3,))
    J = _array(matrix, (2, 10))
    off, on = (branches[k] for k in ("base", "guided"))
    for path in (off, on):
        if not 2 <= len(path) <= 6 or not np.allclose(path[0]["eef"], start, atol=1e-5, rtol=0):
            raise ValueError("Unpaired branch origin or horizon")
        if not np.allclose(path[0]["goals"], goals, atol=1e-5, rtol=0):
            raise ValueError("Unpaired object layout")
    k = min(len(off) - 1, len(on) - 1, window["executed_steps"])
    if not 1 <= k <= 5:
        raise ValueError("Invalid common executed prefix")
    p, q = [_array(path[k]["eef"], (3,)) for path in (off, on)]

    def xy(v):
        return 1000 * np.linalg.norm(goals[:, :2] - v[:2], axis=1)

    s, a, b = map(xy, (start, p, q))
    # A positive margin means the requested site is nearer than ALL competing sites.
    def margin(dist):
        return float(min(dist[1:]) - dist[0])

    delta = (_array(scores["guided"], (5, 7)) - _array(scores["base"], (5, 7)))[:, :2]
    grad = _array(scores["gradient"], (5, 2)).ravel()
    row = dict(step=window["step"], key=window["guidance_query_key"], common_steps=k,
               off_steps=len(off)-1, on_steps=len(on)-1, logged_steps=window["executed_steps"],
               max_action_error=scores["max_action_error"], delta_xy_l2=float(np.linalg.norm(delta[:k])),
               start_xy_mm=float(s[0]), off_xy_mm=float(a[0]), on_xy_mm=float(b[0]),
               off_progress_mm=float(s[0]-a[0]), on_progress_mm=float(s[0]-b[0]),
               gain_mm=float(a[0]-b[0]), relative_gain_mm=margin(b)-margin(a),
               off_margin_mm=margin(a), on_margin_mm=margin(b),
               off_nearest=names[int(a.argmin())], on_nearest=names[int(b.argmin())],
               off_z_mm=float(p[2]*1000), on_z_mm=float(q[2]*1000),
               gradient_norm=float(np.linalg.norm(grad)), grad_cos=None, grad_gap=None,
               grad_winner=None, flow_cos=None, delta_cos=None, grad_delta_cos=None)
    times = ["flow_cos_t0" + str(i) for i in range(5, 0, -1)]
    row.update(dict.fromkeys(times))
    if k == 5:
        refs = [J.T @ (site[:2]-p[:2]) for site in goals]
        cos = [_cos(grad, v) for v in refs]
        row["grad_cos"] = cos[0]
        if None not in cos:
            row["grad_gap"] = cos[0] - max(cos[1:])
            best = sorted(cos, reverse=True)
            row["grad_winner"] = "tie" if best[0]-best[1] <= 1e-6 else names[int(np.argmax(cos))]
        row["delta_cos"] = _cos(delta.ravel(), refs[0])
        row["grad_delta_cos"] = _cos(grad, delta.ravel())
        if "flow_gradients" in scores:
            flow = _array(scores["flow_gradients"], (5, 5, 2))
            values = [_cos(x.ravel(), refs[0]) for x in flow]
            row.update(zip(times, values))
            row["flow_cos"] = mean(values)
    return row


def path_rows(identity, frame):
    """One row per executed step, retaining the original (unbranched) trace."""
    ids = frame["objects"]
    rows = []
    for point in frame["trace"]:
        xy = _array(point["xy_mm"], (len(ids),))
        xyz = _array(point["xyz_mm"], (len(ids),))
        rival = int(np.argmin(xy[1:])) + 1
        rows.append(dict(identity, step=point["step"], target=ids[0],
                         x=point["eef"][0], y=point["eef"][1], z=point["eef"][2],
                         xy_mm=xy[0], xyz_mm=xyz[0], rival=ids[rival], rival_xy_mm=xy[rival],
                         margin_mm=xy[rival]-xy[0], nearest=ids[int(xy.argmin())]))
    end = rows[-1]
    episode = dict(identity, target=ids[0], picked=frame["picked"], following=frame["following"],
                   touch=frame["touch"], close_step=frame["stop_step"],
                   end_x=end["x"], end_y=end["y"], end_z=end["z"], end_nearest=end["nearest"],
                   end_xy_mm=end["xy_mm"], end_xyz_mm=end["xyz_mm"], end_margin_mm=end["margin_mm"],
                   min_xy_mm=min(row["xy_mm"] for row in rows), min_xyz_mm=min(row["xyz_mm"] for row in rows))
    return rows, episode


def report(folder, plan, rows, paths, episodes):
    if not rows or not episodes:
        raise ValueError("No paired train6 windows")
    groups = defaultdict(list)
    for row in rows:
        for label in ("all", "t" + str(row["step"])):
            groups[row["task"], row["arm"], row["model"], label].append(row)
        if row["last_query"]:
            groups[row["task"], row["arm"], row["model"], "last_query"].append(row)
    totals = []
    print("Same state & noise | mm | gradient and delta cosines on complete 5-step windows")
    print("Task       Path          Head      N5/N   grad   flow  delta   gain   relative   on_margin")
    for (task, arm, model, label), group in sorted(groups.items()):
        rec = dict(task=task, arm=arm, model=model, phase=label, n=len(group),
                   full5=sum(r["common_steps"] == 5 for r in group),
                   usable_cos=sum(r["grad_cos"] is not None for r in group),
                   max_action_error=max(r["max_action_error"] for r in group))
        for key in ("grad_cos", "grad_gap", "flow_cos", "delta_cos", "grad_delta_cos", "delta_xy_l2",
                    "off_progress_mm", "on_progress_mm", "gain_mm", "relative_gain_mm", "on_margin_mm"):
            rec[key] = mean(r[key] for r in group)
        totals.append(rec)
        if label == "all":
            data = [rec[k] for k in ("grad_cos", "flow_cos", "delta_cos", "gain_mm", "relative_gain_mm",
                                      "on_margin_mm")]
            print(f"{task:10} {arm:13} {model:8} {rec['full5']:2d}/{len(group):<2d}",
                  " ".join("    n/a" if v is None else f"{v:+7.3f}" for v in data))
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (("windows", rows), ("by_step", totals), ("episodes", episodes), ("paths", paths)):
        _write_csv(folder / (name + ".csv"), data)
    write_json(folder / "summary.json", dict(plan=plan, trajectories=len(episodes),
               paired_queries=len(rows), max_action_error=max(x["max_action_error"] for x in rows),
               by_step=totals))
    print("Saved:", folder, flush=True)
