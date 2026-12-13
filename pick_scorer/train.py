"""Train only the action scorer on frozen pi0.5 features; no policy fine-tuning."""

import argparse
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
    cache = FeatureCache(args.features, args.preferences_dir)
    cache.require_index(train_index)
    cache.require_index(validation_index)
    config = ScorerConfig(cache.context_dim, cache.context_length, cache.horizon,
                          args.width, args.heads, args.layers, args.action_mode)
    config.validate()
    steps = args.steps_per_epoch or math.ceil(len(train_index.pair_rows) / args.batch_size)
    settings = {key: getattr(args, key) for key in (
        "batch_size", "learning_rate", "weight_decay", "grad_clip", "score_penalty", "seed")}
    settings["steps_per_epoch"] = steps
    identity = {"preferences_fingerprint": cache.fingerprint, "encoder": cache.encoder_metadata,
                "model_config": dataclasses.asdict(config), "training_config": settings,
                "training_cache_sha256": cache.sha256}
    if args.resume:
        params, optimizer, saved = load_checkpoint(output / "last.npz")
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
                   selection="validation macro_type_target_accuracy; macro_type_target_loss breaks ties",
                   train_pairs=len(train_index.pair_rows), validation_pairs=len(validation_index.pair_rows)))
    if args.resume:
        run = read_json(output / "run.json")
        run.update(epochs_requested=args.epochs, patience=args.patience,
                   resume_count=run.get("resume_count", 0) + 1)
        write_json(output / "run.json", run)
    step = make_train_step(config, normalization, args.learning_rate, args.weight_decay,
                           args.grad_clip, args.score_penalty)
    predict = make_predict(config, normalization)
    print("Train pairs: {}; validation: {}; balanced sampled steps/epoch: {}".format(
        len(train_index.pair_rows), len(validation_index.pair_rows), steps), flush=True)
    print("Devices: {}; head parameters: {}".format(jax.devices(),
        sum(x.size for x in jax.tree_util.tree_leaves(params))), flush=True)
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
                      "validation": metrics, "best": improved, "seconds": time.monotonic() - started}
            with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            write_json(output / "validation_metrics.json", metrics)
            print("Epoch {:03d}: loss={:.4f}, val macro={:.3f}, val macro loss={:.4f}{}".format(
                epoch, record["train_loss"], metric, validation_loss, " [best]" if improved else ""), flush=True)
            if bad_epochs >= args.patience:
                break
        status = {"status": "complete", "completed_epoch": epoch, "best_validation_macro_accuracy": best_metric,
                  "stopped_early": epoch < args.epochs, "test_evaluated": False}
        write_json(output / "status.json", status)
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
    parser.add_argument("--resume", action="store_true")
    train(Args(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
