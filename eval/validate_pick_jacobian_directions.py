"""Replay direct J.T corrections on the frozen calibration validation windows."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import pick_jacobian_replay as calibration
from eval import replay_pick_guidance as player
from eval.pick_jacobian_directions import (
    METHODS, ROLES, DirectionUnavailable, build_branches, score_endpoints,
)
from pick_scorer.common import file_sha256, preference_fingerprint, read_json, write_json
from pick_scorer.data import PairIndex


VERSION = "pick_jacobian_directions_v1"


def _inputs(work_dir, model_dir):
    """Bind every branch to the existing training fit and its held-out plan."""
    plan = calibration.load_plan(work_dir)
    folder = model_dir or work_dir
    fit = read_json(folder / "fit.json")
    path = folder / "jacobian.npz"
    plan_id = calibration._digest(plan)
    if (fit["split"] != "train" or fit["plan_id"] != plan_id or
            file_sha256(path) != fit["model_sha256"]):
        raise ValueError("Fit is not from this plan or jacobian.npz was changed")
    if calibration.measurements(work_dir, plan, "train")[3]["cases_digest"] != fit["cases_digest"]:
        raise ValueError("Training replays changed since fitting")
    settings = plan["settings"]
    metadata = dict(axes=settings["axes"], plan_id=plan_id, horizon=calibration.HORIZON,
                    split="train", preferences_fingerprint=plan["preferences_fingerprint"],
                    units="mm/raw_command", order="step_then_axis")
    dim = len(settings["axes"])
    with np.load(path, allow_pickle=False) as saved:
        if any(saved[key].item() != value for key, value in metadata.items()):
            raise ValueError("Jacobian metadata disagrees with calibration plan")
        models = dict(full=saved["J"], weighted=saved["weighted"], uniform=saved["uniform"])
    if any(m.shape != (dim, calibration.HORIZON * dim) or not np.isfinite(m).all()
           for m in models.values()):
        raise ValueError("Invalid Jacobian shape or values")
    run = dict(schema=VERSION, plan_id=plan_id, model_sha256=fit["model_sha256"],
               axes=settings["axes"], split="validation", xyz_limit=settings["xyz_limit"],
               atol=settings["atol"], preferences_fingerprint=plan["preferences_fingerprint"])
    return plan, models, run


def _case_path(output_dir, row):
    return output_dir / "cases" / row["suite"] / "{:06d}.json".format(row["number"])


def _read_case(path, row, run_id):
    case = calibration._load(path)
    if (case["run_id"] != run_id or case["window_id"] != row["window_id"]
            or case["status"] not in ("complete", "skipped")):
        raise ValueError("Wrong direction replay case: " + str(path))
    return case


def _prompts(index):
    """Resolve only the two object IDs already selected by the calibration plan."""
    swaps = {}
    for pair in index.pair_rows:
        if pair["pair_type"] != "instruction_swap":
            continue
        positive = index.matches[pair["positive_match_id"]]
        negative = index.matches[pair["negative_match_id"]]
        key = (pair["positive_window_id"], positive["scoring_object_id"], negative["scoring_object_id"])
        swaps.setdefault(key, dict(pair_id=pair["pair_id"], target_prompt=positive["scoring_prompt"],
                                   distractor_prompt=negative["scoring_prompt"]))
    return swaps


def _recording(plan, index, row, group):
    wid = row["window_id"]
    window = index.windows[wid]
    if (group.attrs["task_key"] != row["task"] or
            any(window[k] != row[k] for k in ("window_start", "source_id", "trajectory_id", "split_group_id"))):
        raise ValueError("Plan and validation index disagree: " + wid)
    expected = (plan["controller"] if plan["schema"] == "pick_jacobian_v1"
                else plan["controllers_by_task"][row["task"]])
    calibration._check_controller(expected, calibration._controller(group), "strict", wid)
    return player._recording(group, window, row)


def replay(work_dir, output_dir, *, model_dir=None, preferences_dir=None, suite=None,
           step_norm=None, seed=None, limit=0, retry_skipped=False, validate_only=False,
           env_factory=player._make_env):
    plan, models, run = _inputs(work_dir, model_dir)
    settings = plan["settings"]
    run.update(step_norm=settings["step_norm"] if step_norm is None else step_norm,
               seed=settings["seed"] if seed is None else seed)
    if not 0 < run["step_norm"] <= run["xyz_limit"] <= 1 or limit < 0:
        raise ValueError("Expected 0 < step-norm <= calibrated XYZ limit and nonnegative limit")
    rows = [r for r in plan["windows"] if r["split"] == "validation" and (not suite or r["suite"] == suite)]
    if not rows:
        raise ValueError("No planned validation windows for this selection")
    preferences_dir = preferences_dir or Path(plan["preferences_dir"])
    if preference_fingerprint(preferences_dir) != run["preferences_fingerprint"]:
        raise ValueError("Preferences changed since planning")
    index = PairIndex(preferences_dir, "validation")
    prompts = _prompts(index)
    run_file = output_dir / "run.json"
    if run_file.exists():
        if calibration._load(run_file) != run:
            raise ValueError("Different run settings or model. Choose a new --output-dir.")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a separate empty --output-dir for direction replay")
    elif not validate_only:
        calibration._save(run_file, run)
    run_id = calibration._digest(run)
    print("Validation: {} windows, axes={}, step_norm={}, seed={}".format(
        len(rows), run["axes"], run["step_norm"], run["seed"]), flush=True)
    verified, counts = set(), Counter()
    env, current, processed = None, None, 0
    try:
        for row in rows:
            path = _case_path(output_dir, row)
            if path.exists() and not validate_only:
                old = _read_case(path, row, run_id)
                if old["status"] == "complete" or not retry_skipped:
                    counts["cached_" + old["status"]] += 1
                    continue
            if limit and processed >= limit:
                counts["pending"] += 1
                continue
            processed += 1
            sid, wid = row["source_id"], row["window_id"]
            if sid not in verified:
                calibration._verify_file(index, sid)
                verified.add(sid)
            pair = prompts[wid, row["target_object_id"], row["distractor_object_id"]]
            with h5py.File(index.source_paths[sid], "r") as handle:
                group = handle["data/" + row["trajectory_id"]]
                data, actions = _recording(plan, index, row, group)
                prompt = group.attrs["collection_prompt"]
                if isinstance(prompt, bytes):
                    prompt = prompt.decode("utf-8")
                case = dict(row, **pair, run_id=run_id, collection_prompt=prompt,
                            collection_branch=player._collection_branch(pair, prompt))
                # This is an offline oracle. Use the endpoint after the recorded five
                # actions, never the initial EEF or the end of the whole trajectory.
                seed_i = int(calibration._digest([VERSION, run["seed"], wid])[:16], 16)
                name = "prepare"
                try:
                    data["branches"] = build_branches(
                        actions, data["eef"][-1], data["goals"], models,
                        run["step_norm"], run["xyz_limit"], seed_i)
                    if validate_only:
                        counts["validated"] += 1
                        continue
                    config = json.loads(handle.attrs["config_json"])
                    key = sid, row["task"]
                    if current != key:
                        if env is not None:
                            env.close()
                            env = None
                        env = env_factory(group, config)
                        current = key
                    endpoints = {}
                    for name in data["branches"]:
                        result = player._run_branch(env, group, config, data, name, run["atol"])
                        endpoints[name] = result["endpoint_m"]
                    name = "score"
                    dim = len(run["axes"])
                    scores = score_endpoints(endpoints, data["goals"], dim)
                except (DirectionUnavailable, player.ReplayMismatch) as error:
                    case.update(status="skipped", reason=str(error), branch=name)
                else:
                    deltas = {k: (commands - actions)[:, :dim].tolist()
                              for k, commands in data["branches"].items() if k != "original"}
                    case.update(status="complete", goals_m=data["goals"].tolist(),
                                recorded_endpoint_m=data["eef"][-1].tolist(), endpoints_m=endpoints,
                                deltas=deltas, scores=scores)
                if not validate_only:
                    calibration._save(path, case)
                counts[case["status"]] += 1
                print("[{}/{}] {} {} {} {}".format(sum(counts.values()), len(rows),
                      row["suite"], wid, case["status"], case.get("reason", "")), flush=True)
    finally:
        if env is not None:
            env.close()
    print("Windows: {} {}".format(len(rows), dict(counts)))
    return dict(counts)


def _metrics(cases, role):
    if not cases:
        return {}
    scores = [c["scores"][role] for c in cases]
    gains = {m: np.array([s[m]["gain_mm"] for s in scores]) for m in METHODS}
    metrics = {}
    for method in METHODS:
        rows = [s[method] for s in scores]
        gain = gains[method]
        cos = [v["cosine"] for v in rows if v["cosine"] is not None]
        swapped = np.array([v["vs_swapped_mm"] for v in rows])
        metrics[method] = dict(
            windows=len(cases), mean_gain_mm=float(gain.mean()), median_gain_mm=float(np.median(gain)),
            positive_fraction=float(np.mean(gain > 0)), mean_cosine=float(np.mean(cos)) if cos else None,
            direction_count=len(cos), mean_relative_gain_mm=float(np.mean([v["relative_gain_mm"] for v in rows])),
            mean_vs_swapped_mm=float(swapped.mean()), beats_swapped_fraction=float(np.mean(swapped > 0)),
            mean_vs_random_mm=float(np.mean(gain - gains["random"])))
    metrics["full"]["paired_comparisons"] = {
        m: dict(mean_advantage_mm=float(np.mean(gains["full"] - gains[m])),
                win_fraction=float(np.mean(gains["full"] > gains[m]))) for m in METHODS if m != "full"}
    return metrics


def _report(cases, label):
    result = {role: _metrics(cases, role) for role in ROLES}
    # Count each window only once. A positive average can conceal a correction
    # that only ever reaches one of the two objects.
    result["both_goals"] = {}
    for method in METHODS:
        wins = sum(all(c["scores"][role][method]["gain_mm"] > 0 and
                       c["scores"][role][method]["vs_swapped_mm"] > 0 for role in ROLES) for c in cases)
        result["both_goals"][method] = dict(windows=len(cases), wins=wins, fraction=wins / len(cases))
    for role in ROLES:
        for method, values in result[role].items():
            print("{:<8} {:<10} {:<9} {:3d} {:+9.4f} {:7.1%} {:+10.4f} {:+10.4f} {:+10.4f} {:>8}".format(
                label, role, method, len(cases), values["mean_gain_mm"], values["positive_fraction"],
                values["mean_relative_gain_mm"], values["mean_vs_random_mm"], values["mean_vs_swapped_mm"],
                "{:.4f}".format(values["mean_cosine"]) if values["mean_cosine"] is not None else "n/a"))
    print("{} | closer than original and swapped for both goals: {}".format(
        label, ", ".join("{0}={1[wins]}/{1[windows]}".format(m, result["both_goals"][m])
                         for m in ("full", "weighted", "uniform"))))
    return result


def summarize(work_dir, output_dir, *, model_dir=None):
    plan, _, expected = _inputs(work_dir, model_dir)
    run = calibration._load(output_dir / "run.json")
    if any(run.get(k) != v for k, v in expected.items()):
        raise ValueError("Different plan or model for direction report")
    run_id = calibration._digest(run)
    rows = [r for r in plan["windows"] if r["split"] == "validation"]
    pending = sum(not _case_path(output_dir, row).is_file() for row in rows)
    if pending:
        raise ValueError("{} pending windows. Resume replay before summarizing.".format(pending))
    cases = [_read_case(_case_path(output_dir, row), row, run_id) for row in rows]
    complete = [c for c in cases if c["status"] == "complete"]
    report = dict(run=run, coverage={}, by_suite={}, cases_digest=calibration._digest(cases))
    for suite in plan["settings"]["suites"]:
        selected = [c for c in cases if c["suite"] == suite]
        usable = [c for c in selected if c["status"] == "complete"]
        report["coverage"][suite] = dict(
            requested=len(selected), complete=len(usable), initial_states=len({c["split_group_id"] for c in usable}),
            skipped=dict(Counter(c["reason"] for c in selected if c["status"] == "skipped")))
    print("Validation coverage:", report["coverage"])
    if any(not c["complete"] for c in report["coverage"].values()):
        raise ValueError("A suite has no usable windows. Check skip reasons before comparing.")
    print("Suite    Goal       Model       N   gain_mm    pos%    rel_mm  vs_random vs_swapped  cos_mean")
    for suite in report["coverage"]:
        report["by_suite"][suite] = _report([c for c in complete if c["suite"] == suite], suite)
    report["overall"] = _report(complete, "overall")
    # An alternate annotation only describes an actual error when it matches
    # the collection prompt. Keep this separate from the counterfactual results.
    report["by_collection_branch"] = {
        role: _metrics([c for c in complete if c["collection_branch"] == role], role) for role in ROLES}
    report["by_collection_branch"]["neither_windows"] = sum(c["collection_branch"] is None for c in complete)
    write_json(output_dir / "summary.json", report)
    print("Saved:", output_dir / "summary.json")
    return report


def main(argv=None, *, env_factory=player._make_env):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("replay", "summarize"):
        sub = commands.add_parser(name)
        sub.add_argument("--work-dir", type=Path, required=True, help="Existing forward calibration directory")
        sub.add_argument("--output-dir", type=Path, required=True, help="Separate direction results directory")
        sub.add_argument("--model-dir", type=Path, help="Fit directory if different from work-dir")
        if name == "replay":
            sub.add_argument("--preferences-dir", type=Path, help="Override location if the same index moved")
            sub.add_argument("--step-norm", type=float, help="Five-step L2 budget, defaults to calibration radius")
            sub.add_argument("--seed", type=int, help="Random control seed, defaults to calibration seed")
            sub.add_argument("--suite", choices=calibration.SUITES, help="One validation suite per process")
            sub.add_argument("--limit", type=int, default=0, help="Maximum new windows, zero for all")
            sub.add_argument("--validate-only", action="store_true", help="Check commands without simulation or writes")
            sub.add_argument("--retry-skipped", action="store_true", help="Retry skipped cases, retain completed ones")
    args = vars(parser.parse_args(argv))
    if args.pop("command") == "replay":
        return replay(**args, env_factory=env_factory)
    return summarize(**args)


if __name__ == "__main__":
    main()
