"""Offline controller calibration. See eval/pick_jacobian.md for the Ubuntu workflow."""

import argparse
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import pick_jacobian_replay as probes
from eval.pick_jacobian_math import evaluate, fit_models
from pick_scorer.common import file_sha256, read_json, write_json


def fit(work_dir, *, model_dir=None, ridge=0., max_condition=1e4):
    plan = probes.load_plan(work_dir)
    x, y, _, provenance = probes.measurements(work_dir, plan, "train")
    models, diagnostics = fit_models(x, y, ridge=ridge, max_condition=max_condition)
    folder = model_dir or work_dir
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "jacobian.npz"
    if path.exists() or (folder / "fit.json").exists():
        raise FileExistsError("Choose a new --model-dir to fit again: " + str(folder))
    settings = plan["settings"]
    with path.open("xb") as stream:
        np.savez(stream, J=models["full"], uniform=models["uniform"], weighted=models["weighted"],
                 axes=settings["axes"], horizon=probes.HORIZON, units="mm/raw_command",
                 order="step_then_axis", split="train", plan_id=provenance["plan_id"],
                 preferences_fingerprint=provenance["preferences_fingerprint"])
    report = dict(provenance, diagnostics=diagnostics, axes=settings["axes"], ridge=ridge,
                  max_condition=max_condition, model_sha256=file_sha256(path),
                  units="mm/raw_command", order="step_then_axis", J=models["full"].tolist())
    write_json(folder / "fit.json", report)
    print("Train coverage:", provenance["coverage"])
    print("Design:", diagnostics)
    print("J (mm/raw command, step then axis):\n", models["full"])
    print("Saved:", path)
    return report


def validate(work_dir, *, model_dir=None, min_motion_mm=1e-4):
    folder = model_dir or work_dir
    plan = probes.load_plan(work_dir)
    model_file = folder / "jacobian.npz"
    fit_info = read_json(folder / "fit.json")
    if (fit_info["split"] != "train" or fit_info["plan_id"] != probes._digest(plan)
            or file_sha256(model_file) != fit_info["model_sha256"]):
        raise ValueError("Fit is not from this plan or jacobian.npz was changed")
    # Retrying skipped train cases after fitting changes the effective training set.
    if probes.measurements(work_dir, plan, "train")[3]["cases_digest"] != fit_info["cases_digest"]:
        raise ValueError("Training replays changed. Fit again in a fresh --model-dir.")
    with np.load(model_file, allow_pickle=False) as saved:
        models = dict(uniform=saved["uniform"], weighted=saved["weighted"], full=saved["J"])
    x, y, suites, provenance = probes.measurements(work_dir, plan, "validation")
    report = dict(provenance, model_sha256=fit_info["model_sha256"], min_motion_mm=min_motion_mm,
                  axes=fit_info["axes"], by_suite={})
    print("Validation coverage:", provenance["coverage"])
    print("Suite       Model        directions/N    RMSE_mm    cos_mean    angle50_deg   angle90_deg")
    for label in plan["settings"]["suites"] + ["overall"]:
        mask = suites == label if label != "overall" else np.ones(len(x), dtype=bool)
        scores = evaluate(models, x[mask], y[mask], min_motion_mm=min_motion_mm)
        if label == "overall":
            report["overall"] = scores
        else:
            report["by_suite"][label] = scores
        for name, score in scores.items():
            fields = [score[k] for k in ("rmse_mm", "mean_cosine", "median_angle_deg", "p90_angle_deg")]
            print("{:<11} {:<10} {:>6}/{:<6} {}".format(
                label, name, score["direction_count"], score["count"],
                "   ".join("{:>10.5f}".format(v) if v is not None else "       n/a" for v in fields)))
    write_json(folder / "validation.json", report)
    print("Saved:", folder / "validation.json")
    return report


def main(argv=None, *, env_factory=probes.player._make_env):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("plan", "Check sources and select disjoint train/validation windows without a simulator."),
        ("replay", "Replay missing windows in one split, optionally one suite per process."),
        ("fit", "Estimate three shared matrices from training probes only."),
        ("validate", "Evaluate frozen train matrices on validation probes by suite.")):
        sub = commands.add_parser(name, help=description, description=description,
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        sub.add_argument("--work-dir", type=Path, required=True, help="Calibration plan and replay directory")
        if name in ("fit", "validate"):
            sub.add_argument("--model-dir", type=Path, help="Fit/metrics directory, defaults to work-dir")
        if name == "plan":
            sub.add_argument("--preferences-dir", type=Path, required=True, help="Merged preference index")
            sub.add_argument("--run-json", type=Path, help="Optionally require the index fingerprint of this run")
            sub.add_argument("--suites", nargs="+", choices=probes.SUITES, default=list(probes.SUITES),
                             help="Suites included in the shared fit and validation")
            sub.add_argument("--controller-compatibility", choices=("panda-mounts", "strict"),
                             default="panda-mounts",
                             help="Allow only the two LIBERO Panda mount names to differ across OSC_POSE tasks, "
                                  "or require identical configurations. Replay is always strict.")
            sub.add_argument("--train-per-suite", type=int, default=40, help="Maximum unique training windows per suite")
            sub.add_argument("--validation-per-suite", type=int, default=10,
                             help="Maximum unique validation windows per suite")
            sub.add_argument("--phase", choices=("approach", "all", "near"), default="approach",
                             help="Exclude marked near windows, allow all, or select marked near only")
            sub.add_argument("--axes", choices=("xy", "xyz"), default="xy", help="Controller axes and endpoint axes")
            sub.add_argument("--directions", type=int, default=1, help="Independent +/- direction pairs per window")
            sub.add_argument("--step-norm", type=float, default=.05, help="Joint L2 radius in raw command units")
            sub.add_argument("--xyz-limit", type=float, default=1., help="Max absolute XYZ command; no clipping")
            sub.add_argument("--seed", type=int, default=7, help="Window sampling and direction seed")
            sub.add_argument("--atol", type=float, default=1e-5, help="Replay state and position tolerance")
        elif name == "replay":
            sub.add_argument("--preferences-dir", type=Path, help="Same indices at a new location")
            sub.add_argument("--split", choices=probes.SPLITS, required=True)
            sub.add_argument("--suite", choices=probes.SUITES, help="Restrict to one planned suite")
            sub.add_argument("--limit", type=int, default=0, help="New windows per call, zero for all remaining")
            sub.add_argument("--validate-only", action="store_true", help="Check inputs only; do not mark as completed")
            sub.add_argument("--retry-skipped", action="store_true", help="Retry mismatches; keep completed results")
        elif name == "fit":
            sub.add_argument("--ridge", type=float, default=0., help="Nonnegative ridge coefficient")
            sub.add_argument("--max-condition", type=float, default=1e4, help="Max design matrix condition number")
        elif name == "validate":
            sub.add_argument("--min-motion-mm", type=float, default=1e-4,
                             help="Exclude shorter predicted or actual motions from angle metrics only")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "replay":
        return probes.replay(**args, env_factory=env_factory)
    return {"plan": probes.make_plan, "fit": fit, "validate": validate}[command](**args)


if __name__ == "__main__":
    main()
