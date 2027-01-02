"""Move training objects, keep each baseline query and prompt fixed, compare XY gradients.

Use LIBERO for check/prepare, OpenPI for score. Summary needs neither renderer
nor JAX. The original train6 batches, checkpoints and training data are read only.
"""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from eval import cf19_online as cf, object02_gradients as fixed, train6_sources as source
from eval.cf19_metrics import _write_csv
from eval.object02_gradient_metrics import TIE, _cos, _fmt, _mean, _unit
from eval.object02_swap_metrics import _array, _pct


PARTNERS = {"ood11": "cookies_1", "spatial02": "cookies_1", "spatial05": "akita_black_bowl_1"}
DEST = "train6_swap_xy_v1"


def plan_task(probe, task, response, args):
    from eval import layout_plan as layout

    spec = probe["tasks"][task]
    text = (cf.LIB / "bddl_files" / spec["task_key"]).read_text(encoding="utf-8")
    scene = SimpleNamespace(attrs=dict(bddl_file_content=text, task_spec_json=json.dumps(spec["spec"])))
    objects = list(layout.language.candidate_ids(scene))
    targets = [spec["target"], PARTNERS[task]]
    swaps = [s for s in layout._swaps(scene, objects + ["plate_1"]) if set(s["targets"]) == set(targets)]
    if len(swaps) != 1 or spec["role"] != "pick_pool":
        raise ValueError("No unique train-only swap preserving both instruction bindings for " + task)
    swap = swaps[0]
    groups, prompts = [[swap[k][swap["targets"].index(name)] for name in targets] for k in ("groups", "prompts")]
    if prompts[0] != spec["prompt"]:
        raise ValueError("Expected the exact train6 prompt")
    # A covered support (the box under the bowl) moves with its occupant but
    # cannot compete as an exposed goal. All remaining candidates participate.
    covered = [obj for stack in groups for obj in stack[:-1]]
    exposed = targets + sorted(set(objects) - set(targets) - set(covered))
    return dict(schema=DEST, source=cf.digest(probe), task=spec, name=task, models=probe["models"],
                seed=probe["seed"], swap_xy=targets, groups=groups, prompts=prompts, exposed=exposed,
                object_ids=exposed + covered + ["plate_1"], starts=args.starts, atol=1e-5,
                layout_atol=.003, min_pixels=16, **response)


def _measure(task, model, t, init, plan, goals, endpoints, gradients):
    """Assess the old and new sites against each gradient, then all exposed objects."""
    matrix = _array(plan["matrix"], (2, 10))
    endpoints = _array(endpoints, (2, 3))
    goals = _array(goals, (2, len(plan["object_ids"]), 3))
    gradients = _array(gradients, (2, 2, 5, 2))
    if not np.allclose(endpoints[0], endpoints[1], rtol=0, atol=plan["atol"]):
        raise ValueError("Unpaired endpoint")
    names = plan["exposed"]
    refs = [[_unit(matrix.T @ delta) for delta in xy[:len(names), :2] - endpoint[:2]]
            for xy, endpoint in zip(goals, endpoints)]
    for i, prompt in enumerate(plan["prompts"]):
        pre, post = (_unit(g[i].ravel()) for g in gradients)
        old, new = (ref[i] for ref in refs)
        valid = all(x is not None for x in (pre, post, old, new))
        a, b, c, d = _cos(pre, old), _cos(pre, new), _cos(post, old), _cos(post, new)
        # As in the Object02 swap, a static gradient can improve post_own_cos
        # by accident, but its NewGain is zero.
        both = valid and a > 0 and a - b > TIE and d > 0 and d - c > TIE
        same = valid and ((a - b > TIE and c - d > TIE) or (b - a > TIE and d - c > TIE))
        row = dict(task=task, model=model, init=init, step=t, target=names[i], requested=i == 0,
                   prompt=prompt, valid=valid, pre_own_cos=a, pre_new_cos=b, post_old_cos=c, post_own_cos=d,
                   grad_cos=_cos(pre, post), reference_cos=_cos(old, new), new_gain=d - b if valid else None,
                   both_win=both, same_site=same, pre_x_m=goals[0, i, 0], pre_y_m=goals[0, i, 1],
                   post_x_m=goals[1, i, 0], post_y_m=goals[1, i, 1])
        for prefix, g, ref in zip(("pre", "post"), (pre, post), refs):
            scores = [_cos(g, v) for v in ref]
            gap, winner = None, "undefined"
            if None not in scores:
                gap = scores[i] - max(v for j, v in enumerate(scores) if j != i)
                best, second = sorted(scores, reverse=True)[:2]
                winner = names[int(np.argmax(scores))] if best - second > TIE and best > 0 else "tie_or_nonpositive"
            row[prefix + "_gap"] = gap
            row[prefix + "_winner"] = winner
        row["both_all"] = row["pre_winner"] == row["post_winner"] == names[i]
        yield row


def _score(data, index, scorer, plan):
    x = {k: data[k][index] for k in fixed.INPUTS}
    if (not np.array_equal(x["actions"][0], x["actions"][1])
            or not np.allclose(*x["state"], rtol=0, atol=plan["atol"])
            or np.array_equal(*x["image"])):
        raise ValueError("Expected different images and identical baseline actions and robot state")
    results = [scorer.score_prompts({k: v[i] for k, v in x.items()}, plan["prompts"]) for i in range(2)]
    return dict(goals=data["goals"][index].tolist(), endpoints=data["endpoint"][index].tolist(),
                gradients={m: [r[m]["gradients"].tolist() for r in results] for m in plan["models"]})


def score_task(args, root, plan, inits, scorer):
    from eval.collect_pick_data import _check_linux_host

    if fixed._load(root / "plan.json") != plan:
        raise ValueError("Use the same plans and settings as prepare")
    task = plan["name"]
    rows, skipped = [], []
    for init, group in inits:
        frame, metadata, result = fixed._paths(root, init)
        rec = fixed._load(metadata, init=init, plan=cf.digest(plan), group=group)
        if sorted(rec["starts"] + [r["step"] for r in rec["skipped"]]) != plan["starts"]:
            raise ValueError("Missing or duplicate requested windows")
        key = dict(init=init, receipt=cf.digest(rec), plan=rec["plan"])
        if args.stage == "score":
            fixed._verify_frames(frame, rec)
            if not result.exists():
                windows = []
                if rec["starts"]:
                    _check_linux_host()
                    if scorer is None:
                        paths = {k: Path(v["path"]) for k, v in plan["models"].items()}
                        scorer = fixed.FixedPromptGradients(args.pi, paths)
                        if scorer.checkpoint_sha256 != {k: v["sha"] for k, v in plan["models"].items()}:
                            raise ValueError("Changed model files during scoring")
                    print(f"Scoring {task} init={init} paired windows={rec['starts']}", flush=True)
                    with np.load(frame, allow_pickle=False) as z:
                        data = {k: z[k] for k in fixed.INPUTS + fixed.EVIDENCE}
                    windows = [dict(step=t, **_score(data, i, scorer, plan)) for i, t in enumerate(rec["starts"])]
                fixed._save(result, dict(key, windows=windows))
        measured = fixed._load(result, **key)["windows"]
        if [r["step"] for r in measured] != rec["starts"]:
            raise ValueError("Incomplete or stale scores at " + str(result))
        skipped.extend(dict(task=task, init=init, **r) for r in rec["skipped"])
        for win in measured:
            for model in plan["models"]:
                rows.extend(_measure(task, model, win["step"], init, plan, win["goals"], win["endpoints"],
                                     win["gradients"][model]))
    return scorer, rows, skipped


def _aggregate(rows):
    valid = [r for r in rows if r["valid"]]
    keys = ("pre_own_cos", "post_own_cos", "grad_cos", "reference_cos", "new_gain", "pre_gap", "post_gap")
    return dict(windows=len(rows), valid=len(valid), states=len({r["init"] for r in rows}),
                both_win_rate=_mean(rows, "both_win"), same_site_rate=_mean(valid, "same_site"),
                both_all_rate=_mean(rows, "both_all"), **{k: _mean(valid, k) for k in keys})


def report(folder, plans, n, rows, skipped):
    reasons = Counter(r["reason"] for r in skipped)
    tasks = {}
    print("Requested prompt | fixed baseline actions | Own pre/post, Grad/Ref cosine, NewGain, Both, SameSite, BothAll")
    for task, plan in plans.items():
        omitted = Counter(r["reason"] for r in skipped if r["task"] == task)
        count = n * len(plan["starts"])
        tasks[task] = dict(plan=plan, requested=count, paired=count-sum(omitted.values()), skips=dict(omitted), models={})
        print(f"{task} paired {tasks[task]['paired']}/{count} skipped={dict(omitted)}")
        for model in plan["models"]:
            group = [r for r in rows if r["task"] == task and r["model"] == model]
            primary = [r for r in group if r["requested"]]
            if len(primary) != tasks[task]["paired"] or len(group) != 2 * len(primary):
                raise ValueError("Missing prompt or layout scores")
            a = _aggregate(primary)
            tasks[task]["models"][model] = dict(requested=a, partner=_aggregate([r for r in group if not r["requested"]]),
                by_step={str(t): _aggregate([r for r in primary if r["step"] == t]) for t in plan["starts"]})
            print(f"  {model:8} valid {a['valid']:2}/{a['windows']:<2}  "
                  f"{_fmt(a['pre_own_cos'])}/{_fmt(a['post_own_cos'])}  "
                  f"{_fmt(a['grad_cos'])}/{_fmt(a['reference_cos'])}  {_fmt(a['new_gain'])}  "
                  f"{_pct(a['both_win_rate'])}  {_pct(a['same_site_rate'])}  {_pct(a['both_all_rate'])}")
    result = dict(tasks=tasks, states_per_task=n, requested=sum(d["requested"] for d in tasks.values()),
                  paired=sum(d["paired"] for d in tasks.values()), skips=dict(reasons), excluded=skipped)
    folder.mkdir(parents=True, exist_ok=True)
    if rows:
        _write_csv(folder / "windows.csv", rows)
    cf.write_json(folder / "summary.json", result)
    print(f"Total paired {result['paired']}/{result['requested']} skipped={dict(reasons)}")
    print("Saved:", folder / "summary.json")
    if not rows:
        raise ValueError("All windows excluded. Inspect summary.json for reasons.")


def run(args):
    if args.stage in ("check", "score") and (args.pi is None or not all(
            (args.pi / k).is_dir() for k in ("params", "assets"))):
        raise ValueError("Pass pi05_libero via --pi")
    train = args.work_dir / "train6_s3_h0_seed7"
    probe = source.load_plan(train)
    response = source.response(probe, fixed.CALIBRATION / "jacobian.npz")
    tasks = [t for t in PARTNERS if t in args.tasks]
    plans = {t: plan_task(probe, t, response, args) for t in tasks}
    dest = args.work_dir / DEST
    if args.starts != [0, 15, 30]:
        dest = dest / ("steps_" + "_".join(map(str, args.starts)))
    if args.stage in ("check", "prepare"):
        from eval.train6_swap_replay import capture
        calibration = fixed._check_scene(response)
        for name, plan in plans.items():
            print(args.stage, name, plan["groups"], flush=True)
            batch = source.episodes(train, probe, name, "baseline", args.n)
            child = argparse.Namespace(**dict(vars(args), work_dir=dest / name, atol=plan["atol"]))
            replay = partial(capture, groups=plan["groups"], layout_atol=plan["layout_atol"],
                             min_pixels=plan["min_pixels"])
            fixed.prepare_cache(child, plan, calibration, batch.items(), replay, paired=True)
        return
    scorer, rows, excluded = None, [], []
    for name, plan in plans.items():
        groups = probe["groups"][name]
        inits = [(i, groups[str(i)]) for i in sorted(map(int, groups))[:args.n]]
        scorer, new, skipped = score_task(args, dest / name, plan, inits, scorer)
        rows.extend(new)
        excluded.extend(skipped)
    suffix = "" if tasks == list(PARTNERS) else "_" + "_".join(tasks)
    report(dest / "reports" / f"n{args.n:02d}{suffix}", plans, args.n, rows, excluded)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "prepare", "score", "summary"))
    p.add_argument("--work-dir", type=Path, required=True, help="Existing CF19 layout root")
    p.add_argument("--pi", type=Path)
    p.add_argument("--n", type=int, default=5, help="First N train6 resets per task (not absolute IDs)")
    p.add_argument("--tasks", nargs="+", choices=list(PARTNERS), default=list(PARTNERS))
    p.add_argument("--starts", type=int, nargs="+", default=[0, 15, 30])
    args = p.parse_args(argv)
    if (not 1 <= args.n <= 5 or len(set(args.tasks)) != len(args.tasks)
            or args.starts != sorted(set(args.starts)) or any(t < 0 or t % 5 for t in args.starts)):
        p.error("Use n=1..5, unique tasks, and ascending unique nonnegative multiples of 5")
    run(args)


if __name__ == "__main__":
    main()
