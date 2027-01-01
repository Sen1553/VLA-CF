"""Re-score the original Object02 development swap frames with the four ablation heads."""

import argparse
from pathlib import Path
import numpy as np

from eval import cf19_dev_gradients as dev
from eval import object02_gradients as fixed
from eval import object02_swap_metrics
from eval.collect_pick_data import _check_linux_host
from pick_scorer.fixed_prompt_gradients import FixedPromptGradients, validate_checkpoints
from pick_scorer.common import file_sha256


def verify_heads(records, plan):
    base = dict(records["aligned"]["training_config"])
    ref = base.pop("gradient_alignment")
    if (ref["model_sha256"] != plan["jacobian_sha"] or ref["plan_id"] != plan["calibration"]
            or ref["method"] != "full" or ref["axes"] != "xy" or "layout" in ref or "distractor_rho" in ref):
        raise ValueError("Expected original CF19 Aligned XY reference")
    for key, record in records.items():
        training = dict(record["training_config"])
        g = training.pop("gradient_alignment")
        if (training != base or any(g[k] != ref[k] for k in ("weight", "eps", "model_sha256", "method",
                                                            "axes", "plan_id", "selection"))
                or ("layout" in g) != (key in ("A", "C"))
                or ("distractor_rho" in g) != (key in ("B", "C"))):
            raise ValueError("Wrong ablation configuration for " + key)
    a, b, c = [records[k]["training_config"]["gradient_alignment"] for k in ("A", "B", "C")]
    if (a["layout"] != c["layout"] or b["distractor_rho"] != c["distractor_rho"]
            or not a["labels_sha256"] == b["labels_sha256"] == c["labels_sha256"]):
        raise ValueError("The three ablations must share the relevant data and hyperparameters")


def rescore(folder, cases, scorer, prompts):
    result = []
    for case in cases:
        init = case["init"]
        rows = []
        if case["windows"]:
            _check_linux_host()
            print(folder.name, "init", init, flush=True)
            with np.load(fixed._paths(folder, init)[0], allow_pickle=False) as data:
                for i, window in enumerate(case["windows"]):
                    for k in ("actions",) + fixed.EVIDENCE:
                        if not np.array_equal(data[k][i], window[k]):
                            raise ValueError("Mismatched cached frames and scores")
                    output = scorer.score({k: data[k][i] for k in fixed.INPUTS}, prompts)
                    rows.append(dict(window, models={k: dict(gradients=v["gradients"].tolist())
                                                     for k, v in output.items()}))
        result.append(dict(init=init, group=case["group"], windows=rows, skipped=case["skipped"]))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pi", required=True, type=Path)
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--original-dir", type=Path, default=fixed.DEST)
    p.add_argument("--swap-dir", type=Path, default=dev.DEFAULTS["swap"])
    p.add_argument("--n", type=int, default=50)
    args = p.parse_args(argv)
    if not 1 <= args.n <= 50:
        p.error("--n must be 1..50")
    folder = args.work_dir / "object02_probe" / f"n{args.n:02d}"
    if folder.exists():
        raise FileExistsError("Refusing to replace a previous probe: " + str(folder))
    _, old, plans = dev.plans("swap", [0, 15, 30], 1e-5)
    swapped = plans[dev.CONTROL]
    controls = dev.cases(args.original_dir, old, args.n, verify_frames=True)
    interventions = dev.cases(args.swap_dir, swapped, args.n, verify_frames=True)
    if any(a["source"] != b["source"] for a, b in (
        (fixed._load(fixed._paths(args.original_dir, i)[1]), fixed._load(fixed._paths(args.swap_dir, i)[1]))
        for i in range(args.n))):
        raise ValueError("Different baseline trajectories across layouts")
    paths = dict(aligned=fixed.HEADS["aligned"], **{k: args.work_dir / k / "best.npz" for k in "ABC"})
    records = validate_checkpoints(paths)
    verify_heads(records, old)
    models = {k: dict(sha=file_sha256(path), epoch=records[k]["epoch"]) for k, path in paths.items()}
    _check_linux_host()
    scorer = FixedPromptGradients(args.pi, paths)
    if scorer.checkpoint_sha256 != {k: v["sha"] for k, v in models.items()}:
        raise ValueError("Checkpoints changed while loading")
    plan = dict(swapped, models=models, source_swap=fixed.cf.digest(swapped))
    object02_swap_metrics.report(folder, plan, rescore(args.original_dir, controls, scorer, old["prompts"]),
                                 rescore(args.swap_dir, interventions, scorer, old["prompts"]))


if __name__ == "__main__":
    main()
