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

from .alignment import GradientLabels, evaluate_alignment, format_alignment
from .cache import FeatureCache, pair_batch
from .checkpoint import load_checkpoint, save_checkpoint
from .common import read_json, write_json
from .data import PairIndex
from .engine import _check_alignment, evaluate_pairs, init_optimizer, make_alignment_predict, make_predict, make_train_step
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
    gradient_labels: Path | None = None
    gradient_weight: float = 0.
    gradient_eps: float = 1e-6
    selection: str = "preference"
    distractor_rho: float | None = None
    layout_features: Path | None = None
    layout_groups: int = 1
    layout_fraction: float = 0.25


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
    for name in ("learning_rate", "weight_decay", "grad_clip", "score_penalty", "gradient_weight"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name in ("learning_rate", "grad_clip") and value == 0):
            raise ValueError("Invalid " + name)
    if bool(args.gradient_weight) != (args.gradient_labels is not None):
        raise ValueError("Use --gradient-labels together with a positive --gradient-weight")
    if args.gradient_weight and args.action_mode != "full":
        raise ValueError("Gradient alignment requires --action-mode full")
    if args.distractor_rho is not None and (not args.gradient_weight or not 0 <= args.distractor_rho <= 1):
        raise ValueError("--distractor-rho requires gradient supervision and a value in [0,1]")
    if args.layout_features is not None and (not args.gradient_weight or args.layout_groups < 1
                                             or not 0 < args.layout_fraction < 1 or args.state_mode != "none"):
        raise ValueError("Layouts need gradient supervision, --state-mode none, groups >=1 and fraction in (0,1)")
    if args.selection not in ("preference", "joint") or (args.selection == "joint" and not args.gradient_weight):
        raise ValueError("--selection joint requires gradient supervision")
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
    labels = None
    layouts = None
    selection = "validation macro_type_target_accuracy; macro_type_target_loss breaks ties"
    if args.gradient_weight:
        _check_alignment(config, args.gradient_eps)
        labels = GradientLabels(args.gradient_labels, cache, include_distractors=args.distractor_rho is not None)
        coverage = {index.split: labels.require_index(index, cache) for index in (train_index, validation_index)}
        settings["gradient_alignment"] = dict(labels.identity, weight=args.gradient_weight,
                                              eps=args.gradient_eps, selection=args.selection, coverage=coverage)
        print("Gradient alignment: {} {} weight={} coverage={}".format(
            labels.identity["method"], labels.identity["axes"], args.gradient_weight, coverage), flush=True)
        if args.distractor_rho is not None:
            settings["gradient_alignment"]["distractor_rho"] = args.distractor_rho
            print("Top-1 distractor alignment | rho =", args.distractor_rho, flush=True)
        if args.layout_features is not None:
            from .layout_features import LayoutCache
            layouts = LayoutCache(args.layout_features, train_index, cache, labels)
            layout_config = dict(layouts.identity, fraction=args.layout_fraction, groups_per_step=args.layout_groups)
            settings["gradient_alignment"]["layout"] = layout_config
            print("Paired layout supervision:", layout_config, flush=True)
        if args.selection == "joint":
            selection = "minimize validation balanced preference loss + gradient_weight * (1 - mean cosine)"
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
    best_joint = float("inf")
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
        if args.selection == "joint":
            best_joint = saved["best_joint_loss"]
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
                   selection=selection,
                   train_pairs=len(train_index.pair_rows), validation_pairs=len(validation_index.pair_rows)))
    if args.resume:
        run = read_json(output / "run.json")
        run.update(model_config=identity["model_config"], epochs_requested=args.epochs, patience=args.patience,
                   phase_sampling=train_index.phase_sampling, priority_sampling=priority,
                   validation_warnings=validation_warnings,
                   resume_count=run.get("resume_count", 0) + 1)
        write_json(output / "run.json", run)
    step = make_train_step(config, normalization, args.learning_rate, args.weight_decay,
                           args.grad_clip, args.score_penalty, gradient_weight=args.gradient_weight,
                           gradient_eps=args.gradient_eps, distractor_rho=args.distractor_rho)
    predict = make_predict(config, normalization)
    if labels:
        alignment_predict = make_alignment_predict(config, normalization, args.gradient_eps)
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
    print("Selection: " + selection, flush=True)
    try:
        for epoch in range(start_epoch + 1, args.epochs + 1):
            started = time.monotonic()
            sampled = train_index.make_batch_indices(args.batch_size, steps, args.seed + epoch)
            if layouts is not None:
                # Separate RNG leaves preference draws unchanged across all four arms.
                layout_draws = layouts.sample(steps, args.layout_groups, np.random.SeedSequence([args.seed, epoch, 1]))
            losses = []
            components = []
            for step_number, positions in enumerate(sampled):
                batch, rows = pair_batch(train_index, cache, positions)
                if labels:
                    labels.attach_pairs(batch, rows)
                    if layouts is not None:
                        batch["layout"] = layouts.fetch(layout_draws[step_number])
                        batch["layout_fraction"] = np.float32(args.layout_fraction)
                    params, optimizer, loss, grad_norm, aux = step(params, optimizer, batch)
                    components.append(jax.device_get(aux))
                else:
                    params, optimizer, loss, grad_norm = step(params, optimizer, batch)
                value, gradient = float(loss), float(grad_norm)
                if not math.isfinite(value) or not math.isfinite(gradient):
                    raise FloatingPointError("Nonfinite optimization; last completed epoch is preserved")
                losses.append(value)
            metrics, _ = evaluate_pairs(params, config, normalization, validation_index, cache,
                                        args.batch_size, predict=predict)
            metric, validation_loss = metrics["macro_type_target_accuracy"], metrics["macro_type_target_loss"]
            if labels:
                alignment = evaluate_alignment(params, validation_index, cache, labels,
                                               args.batch_size, alignment_predict)
                metrics["gradient_alignment"] = alignment
                metrics["joint_loss"] = validation_loss + args.gradient_weight * (1 - alignment["overall"]["mean_cosine"])
            if args.selection == "joint":
                improved = metrics["joint_loss"] < best_joint - 1e-6
                if improved:
                    best_joint = metrics["joint_loss"]
            else:
                improved = (metric > best_metric + 1e-8 or
                            (abs(metric - best_metric) <= 1e-8 and validation_loss < best_loss - 1e-6))
            if improved:
                best_metric, best_loss, bad_epochs = metric, validation_loss, 0
            else:
                bad_epochs += 1
            metadata = dict(identity, normalization=normalization, epoch=epoch,
                            best_metric=best_metric, best_loss=best_loss, bad_epochs=bad_epochs,
                            validation_metrics=metrics)
            if args.selection == "joint":
                metadata["best_joint_loss"] = best_joint
            if improved:
                save_checkpoint(output / "best.npz", params, optimizer, metadata)
            save_checkpoint(output / "last.npz", params, optimizer, metadata)
            record = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "sampled_phase_counts": dict(Counter(train_index.pair_rows[i]["phase"] for i in sampled.flat)),
                      "validation": metrics, "best": improved, "seconds": time.monotonic() - started}
            if labels:
                count = sum(int(c["gradient_count"]) for c in components)
                record.update(train_preference_loss=float(np.mean([c["preference_loss"] for c in components])),
                              train_gradient_loss=float(np.mean([c["gradient_loss"] for c in components])),
                              train_gradient_count=count,
                              train_gradient_cosine=(sum(float(c["gradient_count"] * c["gradient_cosine"])
                                                         for c in components) / count if count else None))
                if layouts is not None:
                    record.update(train_layout_loss=float(np.mean([c["layout_loss"] for c in components])),
                                  train_layout_cosine=float(np.mean([c["layout_cosine"] for c in components])))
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
            if labels:
                print("  train_pref={:.5f} train_grad={:.5f} valid_sides={} val_joint={:.5f} | {}".format(
                    record["train_preference_loss"], record["train_gradient_loss"], count,
                    metrics["joint_loss"], format_alignment(alignment)), flush=True)
                if layouts is not None:
                    print("  layout_loss={train_layout_loss:.5f} layout_cos={train_layout_cosine:+.4f}".format(
                        **record), flush=True)
            if bad_epochs >= args.patience:
                break
        status = {"status": "complete", "completed_epoch": epoch, "best_validation_macro_accuracy": best_metric,
                  "stopped_early": epoch < args.epochs, "test_evaluated": False}
        if args.selection == "joint":
            status["best_validation_joint_loss"] = best_joint
            status["selected_validation_macro_accuracy"] = status.pop("best_validation_macro_accuracy")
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
    parser.add_argument("--gradient-labels", type=Path, help="Train/validation directions from build_gradient_labels")
    parser.add_argument("--gradient-weight", type=float, default=Args.gradient_weight,
                        help="Weight on gradient alignment, disabled by default")
    parser.add_argument("--gradient-eps", type=float, default=Args.gradient_eps,
                        help="Floor on the joint action gradient L2 norm")
    parser.add_argument("--distractor-rho", type=float, help="Enable differentiable hardest-rival weighting, e.g. 0.5")
    parser.add_argument("--layout-features", type=Path, help="Train-only paired layout HDF5")
    parser.add_argument("--layout-groups", type=int, default=Args.layout_groups, help="Four matches per group")
    parser.add_argument("--layout-fraction", type=float, default=Args.layout_fraction,
                        help="Fraction of alignment loss from layout groups, independent of preference loss")
    parser.add_argument("--selection", choices=("preference", "joint"), default=Args.selection,
                        help="Early stop on original preference accuracy or combined validation loss")
    parser.add_argument("--resume", action="store_true")
    train(Args(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
