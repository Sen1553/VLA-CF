"""Train only the action scorer on frozen pi0.5 features; no policy fine-tuning."""

import argparse
from collections import Counter, defaultdict
import dataclasses
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from .cache import FeatureCache, pair_batch
from .checkpoint import load_checkpoint, save_checkpoint
from .common import read_json, write_json
from .data import PairIndex
from .engine import evaluate_pairs, init_optimizer, make_predict, make_train_step
from .model import ScorerConfig, init_params
from .reporting import format_training_epoch


@dataclasses.dataclass
class Args:
    preferences_dir: Path
    features: Path
    output_dir: Path
    epochs: int = 30
    batch_size: int = 16
    steps_per_epoch: int = 0
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    score_penalty: float = 0.001
    width: int = 128
    heads: int = 4
    layers: int = 2
    seed: int = 7
    patience: int = 8
    action_mode: str = "full"
    resume: bool = False
    state_mode: str = "full"


def _validation_warnings(train_index, validation_index):
    """Selection uses nonempty metric cells only, so report missing coverage."""
    def cells(index):
        return {(row["pair_type"], row.get("task_key", row["scene_id"]), row["positive_target_object"])
                for row in index.pair_rows}

    warnings = []
    missing = cells(train_index) - cells(validation_index)
    if missing:
        examples = sorted({f"{kind}/{target}" for kind, _, target in missing})
        warnings.append("Validation lacks {} training type/scene/target groups ({}). "
                        "Balanced metrics omit absent groups.".format(len(missing), ", ".join(examples[:4])))
    targets, groups = defaultdict(set), defaultdict(set)
    for row in validation_index.pair_rows:
        scene, target = row.get("task_key", row["scene_id"]), row["positive_target_object"]
        targets[scene].add(target)
        groups[scene, target].add(row["positive_split_group_id"])
    if any(len(values) < 2 for values in targets.values()):
        warnings.append("Validation has a scene with only one positive target. "
                        "A fixed prompt preference may score perfectly there.")
    if any(len(values) == 1 for values in groups.values()):
        warnings.append("At least one validation target is supported by only one initial state.")
    if ("target_selection" in train_index.phase_sampling["expected"]
            and "target_selection" not in validation_index.phase_sampling["expected"]):
        warnings.append("Validation has no target_selection pairs. Metrics cannot assess early target choice.")
    return warnings


def train(args):
    for name in ("epochs", "batch_size", "patience"):
        if getattr(args, name) < 1:
            raise ValueError(name + " must be positive")
    if args.steps_per_epoch < 0 or args.seed < 0:
        raise ValueError("steps_per_epoch and seed must be nonnegative")
    for name in ("learning_rate", "weight_decay", "grad_clip", "score_penalty"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name in ("learning_rate", "grad_clip") and value == 0):
            raise ValueError("Invalid " + name)
    output = Path(args.output_dir)
    if output.exists() and not args.resume:
        raise FileExistsError("Choose a new output directory or explicitly use --resume")
    if args.resume and not (output / "last.npz").is_file():
        raise FileNotFoundError("--resume requires output_dir/last.npz")
    train_index = PairIndex(args.preferences_dir, "train")
    validation_index = PairIndex(args.preferences_dir, "validation")
    if not train_index.pair_rows or not validation_index.pair_rows:
        raise ValueError("Both train and validation need preference pairs; test is never substituted")
    validation_warnings = _validation_warnings(train_index, validation_index)
    cache = FeatureCache(args.features, args.preferences_dir)
    cache.require_index(train_index)
    cache.require_index(validation_index)
    config = ScorerConfig(cache.context_dim, cache.context_length, cache.horizon,
                          args.width, args.heads, args.layers,
                          action_mode=args.action_mode, state_mode=args.state_mode)
    config.validate()
    if config.state_mode == "none":
        # Removing the head projection cannot remove state tokens in the frozen prefix.
        encoder = cache.encoder_metadata
        if (encoder.get("discrete_state_input") is not False
                or encoder.get("model_config", {}).get("discrete_state_input", False) is not False):
            raise ValueError("--state-mode none requires features exported with discrete_state_input=False")
    steps = args.steps_per_epoch or math.ceil(len(train_index.pair_rows) / args.batch_size)
    settings = {key: getattr(args, key) for key in (
        "batch_size", "learning_rate", "weight_decay", "grad_clip", "score_penalty", "seed")}
    settings["steps_per_epoch"] = steps
    priority = train_index.priority_sampling
    if priority:
        settings["pair_sampling"] = {key: priority[key] for key in ("policy", "factors", "max_window_multiplier")}
    if train_index.phase_prior:
        # The preference fingerprint covers the phase prior. Bind the cap
        # separately so that future changes to sampler defaults cannot resume
        # a run with different draw probabilities.
        settings["max_window_multiplier"] = train_index.phase_sampling["max_window_multiplier"]
    identity = {"preferences_fingerprint": cache.fingerprint, "encoder": cache.encoder_metadata,
                "model_config": dataclasses.asdict(config), "training_config": settings,
                "training_cache_sha256": cache.sha256}
    if args.resume:
        params, optimizer, saved = load_checkpoint(output / "last.npz")
        # Older checkpoints always include the state projection.
        saved["model_config"].setdefault("state_mode", "full")
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError("Resume data, encoder, architecture or optimizer configuration differs")
        params, optimizer = jax.tree_util.tree_map(jnp.asarray, (params, optimizer))
        normalization = saved["normalization"]
        start_epoch, best_metric, best_loss, bad_epochs = (
            saved["epoch"], saved["best_metric"], saved["best_loss"], saved["bad_epochs"])
        if args.epochs <= start_epoch:
            raise ValueError("--epochs must exceed the resumed epoch")
        if bad_epochs >= args.patience:
            raise ValueError("Early stopping already reached; increase --patience to continue")
    else:
        normalization = cache.fit_normalization(train_index)
        params = init_params(config, jax.random.PRNGKey(args.seed))
        optimizer = init_optimizer(params)
        start_epoch, best_metric, best_loss, bad_epochs = 0, -1.0, float("inf"), 0
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "normalization.json", normalization)
        write_json(output / "run.json", dict(identity, epochs_requested=args.epochs,
                   patience=args.patience, jax_version=jax.__version__,
                   devices=[str(device) for device in jax.devices()],
                   phase_sampling=train_index.phase_sampling, priority_sampling=priority,
                   validation_warnings=validation_warnings,
                   selection="validation macro_type_target_accuracy; macro_type_target_loss breaks ties",
                   train_pairs=len(train_index.pair_rows), validation_pairs=len(validation_index.pair_rows)))
    if args.resume:
        run = read_json(output / "run.json")
        run.update(model_config=identity["model_config"], epochs_requested=args.epochs, patience=args.patience,
                   phase_sampling=train_index.phase_sampling, priority_sampling=priority,
                   validation_warnings=validation_warnings,
                   resume_count=run.get("resume_count", 0) + 1)
        write_json(output / "run.json", run)
    step = make_train_step(config, normalization, args.learning_rate, args.weight_decay,
                           args.grad_clip, args.score_penalty)
    predict = make_predict(config, normalization)
    print("Train pairs: {}; validation: {}; balanced sampled steps/epoch: {}".format(
        len(train_index.pair_rows), len(validation_index.pair_rows), steps), flush=True)
    phase_mass = train_index.phase_sampling["expected"]
    phases = train_index.phase_prior or sorted(phase_mass)
    print("Expected train draws by phase: " + ", ".join(
        "{}={:.1%}".format(phase, phase_mass.get(phase, 0.0)) for phase in phases), flush=True)
    if priority:
        for kind, stats in priority["by_type"].items():
            print("Train draws within {} (base -> expected) ".format(kind) + ", ".join(
                "{} {:.1%} -> {:.1%}".format(tier, stats["before"][tier], prob)
                for tier, prob in stats["after"].items()), flush=True)
    for warning in validation_warnings:
        print("WARNING: " + warning, flush=True)
    print("Devices: {}; head parameters: {}".format(jax.devices(),
        sum(x.size for x in jax.tree_util.tree_leaves(params))), flush=True)
    print("Action mode: {}; state mode: {}".format(config.action_mode, config.state_mode), flush=True)
    print("Run directory: {}".format(output.resolve()), flush=True)
    print("train_objective includes confidence weights + score regularization; val_bal_loss is unweighted pair loss, "
          "averaged equally over type x target groups. These loss scales differ.", flush=True)
    print("Selection: val_bal_acc first, val_bal_loss breaks ties; these are offline ranking metrics.", flush=True)
    try:
        for epoch in range(start_epoch + 1, args.epochs + 1):
            started = time.monotonic()
            sampled = train_index.make_batch_indices(args.batch_size, steps, args.seed + epoch)
            losses = []
            for positions in sampled:
                batch, _ = pair_batch(train_index, cache, positions)
                params, optimizer, loss, grad_norm = step(params, optimizer, batch)
                value, gradient = float(loss), float(grad_norm)
                if not math.isfinite(value) or not math.isfinite(gradient):
                    raise FloatingPointError("Nonfinite optimization; last completed epoch is preserved")
                losses.append(value)
            metrics, _ = evaluate_pairs(params, config, normalization, validation_index, cache,
                                        args.batch_size, predict=predict)
            metric, validation_loss = metrics["macro_type_target_accuracy"], metrics["macro_type_target_loss"]
            improved = (metric > best_metric + 1e-8 or
                        (abs(metric - best_metric) <= 1e-8 and validation_loss < best_loss - 1e-6))
            if improved:
                best_metric, best_loss, bad_epochs = metric, validation_loss, 0
            else:
                bad_epochs += 1
            metadata = dict(identity, normalization=normalization, epoch=epoch,
                            best_metric=best_metric, best_loss=best_loss, bad_epochs=bad_epochs,
                            validation_metrics=metrics)
            if improved:
                save_checkpoint(output / "best.npz", params, optimizer, metadata)
            save_checkpoint(output / "last.npz", params, optimizer, metadata)
            record = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "sampled_phase_counts": dict(Counter(train_index.pair_rows[i]["phase"] for i in sampled.flat)),
                      "validation": metrics, "best": improved, "seconds": time.monotonic() - started}
            if priority:
                observed = defaultdict(Counter)
                for i in sampled.flat:
                    row = train_index.pair_rows[i]
                    observed[row["pair_type"]][row["sampling"]["tier"]] += 1
                record["sampled_priority_counts"] = dict(observed)
            with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            write_json(output / "validation_metrics.json", metrics)
            print(format_training_epoch(epoch, record["train_loss"], metrics, improved, bad_epochs, args.patience), flush=True)
            if bad_epochs >= args.patience:
                break
        status = {"status": "complete", "completed_epoch": epoch, "best_validation_macro_accuracy": best_metric,
                  "stopped_early": epoch < args.epochs, "test_evaluated": False}
        write_json(output / "status.json", status)
        best_epoch = load_checkpoint(output / "best.npz")[2]["epoch"]
        print("{} after epoch {}. Best checkpoint: {} (epoch {}). Test was not evaluated.".format(
            "Early stopping" if bad_epochs >= args.patience else "Training finished", epoch,
            output / "best.npz", best_epoch), flush=True)
        return status
    except BaseException as exc:
        write_json(output / "status.json", {"status": "interrupted_or_error", "error": type(exc).__name__,
                                           "message": str(exc), "test_evaluated": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preferences_dir", "features", "output_dir"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in ("epochs", "batch_size", "steps_per_epoch", "width", "heads", "layers", "seed", "patience"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Args, name))
    for name in ("learning_rate", "weight_decay", "grad_clip", "score_penalty"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(Args, name))
    parser.add_argument("--action-mode", choices=("full", "none"), default="full")
    parser.add_argument("--state-mode", choices=("full", "none"), default="full",
                        help="Use 'none' to omit the proprioceptive state projection during training and inference.")
    parser.add_argument("--resume", action="store_true")
    train(Args(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
